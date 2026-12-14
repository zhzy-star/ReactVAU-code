"""Per-process fault traces and batch context without copying GPU tensor data."""

import faulthandler
import functools
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

SAMPLE_KEY = "_ablation_debug_samples"
_process = None
_fault_files = []  # Keep descriptors alive for faulthandler, including after fork.
_context = {}
_installed = False
_memory_phases = {
    "train_begin", "batch_begin", "batch_end", "batch_exception",
    "forward_begin", "forward_end", "forward_exception", "backward_begin", "backward_end",
    "optimizer_step_end", "vision_memory_begin", "vision_memory_end",
    "projector_begin", "projector_end", "memory_select_begin", "memory_select_end",
    "siglip_softmax_before", "siglip_softmax_after", "siglip_softmax_exception",
}


def cuda_memory(device=None):
    """Read allocator/driver counters without allocating tensors or resetting peaks."""
    import torch
    if device is not None:
        device = torch.device(device)
        if device.type != "cuda":
            return {"device": str(device)}
    # Do not initialize CUDA in CPU-only tests or forked DataLoader workers.
    if not torch.cuda.is_initialized():
        return {"cuda_initialized": False}
    try:
        device = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        stats = torch.cuda.memory_stats(device)
        free, total = torch.cuda.mem_get_info(device)
        return {
            "device": str(device), "allocated_bytes": stats.get("allocated_bytes.all.current", 0),
            "reserved_bytes": stats.get("reserved_bytes.all.current", 0),
            "peak_allocated_bytes": stats.get("allocated_bytes.all.peak", 0),
            "peak_reserved_bytes": stats.get("reserved_bytes.all.peak", 0),
            "active_bytes": stats.get("active_bytes.all.current", 0),
            "inactive_split_bytes": stats.get("inactive_split_bytes.all.current", 0),
            "allocation_retries": stats.get("num_alloc_retries", 0),
            "num_ooms": stats.get("num_ooms", 0),
            "driver_free_bytes": free, "driver_total_bytes": total,
            "allocator_backend": torch.cuda.get_allocator_backend(),
        }
    except Exception:
        # A preceding CUDA failure can surface in a diagnostic query as well.
        # Retain its traceback without replacing the actual training exception.
        return {"query_error": traceback.format_exc()}


def process_log():
    global _process
    pid = os.getpid()
    if _process is None or _process[0] != pid:
        directory = Path(os.environ["ABLAT_DIAGNOSTIC_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        stem = directory / f"rank{os.environ.get('RANK', '0')}_pid{pid}"
        faults = open(str(stem) + ".fault.log", "a", buffering=1)
        _fault_files.append(faults)
        faulthandler.enable(file=faults, all_threads=True)
        faulthandler.register(signal.SIGUSR2, file=faults, all_threads=True)
        fd = os.open(str(stem) + ".jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        _process = (pid, fd)
    return _process[1]


def event(phase, **values):
    fd = process_log()
    if os.environ.get("ABLAT_CUDA_MEMORY_LOG") == "1" and phase in _memory_phases:
        values["cuda_memory"] = cuda_memory(values.get("cuda_device", _context.get("cuda_device")))
    record = {"time_ns": time.time_ns(), "rank": int(os.environ.get("RANK", "0")),
              "pid": os.getpid(), **_context, "phase": phase, **values}
    # os.write avoids buffered Python data being lost on a fatal signal.
    payload = (json.dumps(record, ensure_ascii=True, default=str) + "\n").encode()
    while payload:
        payload = payload[os.write(fd, payload):]


def shapes(value):
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"shape": list(value.shape), "dtype": str(value.dtype),
                "device": str(value.device) if hasattr(value, "device") else None}
    if isinstance(value, (list, tuple)):
        return [shapes(item) for item in value]
    if isinstance(value, dict):
        return {key: shapes(item) for key, item in value.items()}
    return None


def seed_worker(worker_id):
    event("worker_start", worker_id=worker_id)
    from transformers.trainer_utils import seed_worker as original
    original(worker_id)


def traced_method(cls, method, phase):
    original = getattr(cls, method)

    @functools.wraps(original)
    def traced(self, *args, **kwargs):
        event(phase + "_begin", inputs=shapes(args), kwargs=shapes(kwargs))
        result = original(self, *args, **kwargs)
        event(phase + "_end", output=shapes(result))
        return result

    setattr(cls, method, traced)


def install_softmax_memory_trace():
    """Trace only softmax calls directly made by the original SigLIP attention."""
    import torch.nn.functional as functional
    from llava.model.multimodal_encoder.siglip_encoder import SigLipAttention
    original = functional.softmax
    if getattr(original, "_ablation_memory_trace", False):
        return
    caller_code = SigLipAttention.forward.__code__

    @functools.wraps(original)
    def softmax(input, *args, **kwargs):
        frame = sys._getframe(1)
        matches = frame.f_code is caller_code
        layer = getattr(frame.f_locals.get("self"), "_ablation_debug_name", "SigLipAttention") if matches else None
        del frame  # Do not retain a frame holding Q/K/V or attention tensors.
        if not matches:
            return original(input, *args, **kwargs)
        details = {"layer": layer, "input": shapes(input), "cuda_device": str(input.device),
                   "dim": kwargs.get("dim", args[0] if args else None),
                   "output_dtype": str(kwargs.get("dtype", input.dtype))}
        # Write the intended operation first, before querying the CUDA driver.
        event("siglip_softmax_call", **details)
        event("siglip_softmax_before", **details)
        try:
            result = original(input, *args, **kwargs)
        except BaseException:
            event("siglip_softmax_exception", **details, traceback=traceback.format_exc())
            raise
        event("siglip_softmax_after", layer=layer, output=shapes(result), cuda_device=str(input.device))
        return result

    softmax._ablation_memory_trace = True
    functional.softmax = softmax


def install(checkpoint=None):
    """Trace fresh or resumed training; an explicit checkpoint forces restoration."""
    global _installed
    if _installed:
        return
    import llava.train.train as training
    import llava.train.llava_trainer as trainer_module
    from llava.model.llava_arch import LlavaMetaForCausalLM
    from llava.model.multimodal_projector.projector_FSTW_PEMF import ToMe_FSTW_PEMF
    from transformers import TrainerCallback
    from ablation.memory import install as install_memory
    from llava.model.multimodal_encoder.siglip_encoder import SigLipAttention

    if os.environ.get("ABLAT_CUDA_MEMORY_LOG") == "1":
        install_softmax_memory_trace()

    original_get_item = training.LazySupervisedDataset._get_item

    def get_item(self, index):
        source = self.list_data_dict[index]
        sample = {"index": int(index), "id": source.get("id", index),
                  "video": source.get("video"), "image": source.get("image"),
                  "task": source.get("task"), "start": source.get("start"), "end": source.get("end")}
        event("sample_begin", sample=sample)
        try:
            result = original_get_item(self, index)
        except BaseException:
            event("sample_exception", sample=sample, traceback=traceback.format_exc())
            raise
        result[SAMPLE_KEY] = sample
        event("sample_end", sample=sample, input_ids=shapes(result.get("input_ids")),
              images=shapes(result.get("image")))
        return result

    training.LazySupervisedDataset._get_item = get_item
    original_collate = training.DataCollatorForSupervisedDataset.__call__

    def collate(self, instances):
        result = original_collate(self, instances)
        result[SAMPLE_KEY] = [item[SAMPLE_KEY] for item in instances]
        return result

    training.DataCollatorForSupervisedDataset.__call__ = collate
    trainer_module.seed_worker = seed_worker
    traced_method(ToMe_FSTW_PEMF, "forward", "projector")
    traced_method(LlavaMetaForCausalLM, "encode_image_video_memory_batch", "vision_memory")
    # The Qwen training path uses this method, whose return includes the actual
    # post-insertion/post-truncation LLM embeddings, positions and attention mask.
    traced_method(LlavaMetaForCausalLM, "prepare_inputs_labels_for_multimodal", "llm_inputs")

    # The original entry point installs its variant later. Wrap its factory so
    # the final selected MemoryManager is the one that gets traced.
    import ablation.memory as memory

    def install_traced_memory(variant):
        cls, audit = install_memory(variant)
        original = cls.get_memory_tokens

        @functools.wraps(original)
        def get_memory_tokens(self, *args, **kwargs):
            event("memory_select_begin", variant=variant)
            result = original(self, *args, **kwargs)
            event("memory_select_end", variant=variant, output=shapes(result),
                  branches={name: sum(t.numel() // self.hidden_size for t in values)
                            for name, values in (("pemf", self.memory_long),
                                                 ("sftw", self.memory_short),
                                                 ("pool", self.anomaly_pool),
                                                 ("current", self.memory_now))})
            return result

        cls.get_memory_tokens = get_memory_tokens
        return cls, audit

    memory.install = install_traced_memory

    class ResumeAudit(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer

        def on_train_begin(self, args, state, control, **kwargs):
            expected_step = self.trainer._diagnostic_expected_step
            if state.global_step != expected_step:
                raise RuntimeError(f"Expected resume step {expected_step}, got {state.global_step}")
            engine = self.trainer.deepspeed
            if engine.global_steps != expected_step:
                raise RuntimeError(f"DeepSpeed did not restore step {expected_step}")
            scheduler = engine.lr_scheduler.state_dict()
            if scheduler.get("last_epoch") != expected_step:
                raise RuntimeError(f"DeepSpeed did not restore scheduler step {expected_step}")
            _context.update(global_step=state.global_step, cuda_device=str(args.device))
            event("train_begin", checkpoint=self.trainer._diagnostic_checkpoint, max_steps=state.max_steps,
                  deepspeed_global_steps=engine.global_steps, scheduler=scheduler)

        def on_step_end(self, args, state, control, **kwargs):
            _context["global_step"] = state.global_step
            event("optimizer_step_end")

        def on_train_end(self, args, state, control, **kwargs):
            event("train_end", global_step=state.global_step, max_steps=state.max_steps)
            if state.global_step < state.max_steps:
                raise RuntimeError("Training stopped before the planned final step")

    original_trainer = training.LLaVATrainer

    class DiagnosticTrainer(original_trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            for name, module in self.model.named_modules():
                if isinstance(module, SigLipAttention):
                    module._ablation_debug_name = name
            self.add_callback(ResumeAudit(self))
            self._diagnostic_microbatch = 0
            self._diagnostic_expected_step = 0
            self._diagnostic_checkpoint = None
            backward = self.accelerator.backward

            def traced_backward(*args, **kwargs):
                event("backward_begin")
                result = backward(*args, **kwargs)
                event("backward_end")
                return result

            self.accelerator.backward = traced_backward

        def train(self, resume_from_checkpoint=None, *args, **kwargs):
            selected = str(checkpoint) if checkpoint is not None else resume_from_checkpoint
            if selected is True:
                from transformers.trainer_utils import get_last_checkpoint
                selected = get_last_checkpoint(self.args.output_dir)
                if selected is None:
                    raise ValueError("Requested resume but no checkpoint exists")
            self._diagnostic_checkpoint = str(selected) if selected else None
            self._diagnostic_expected_step = (
                json.loads((Path(selected) / "trainer_state.json").read_text())["global_step"] if selected else 0
            )
            event("resume_requested", checkpoint=self._diagnostic_checkpoint,
                  expected_step=self._diagnostic_expected_step)
            return super().train(selected, *args, **kwargs)

        def _load_rng_state(self, checkpoint_path):
            result = super()._load_rng_state(checkpoint_path)
            event("rng_restored", checkpoint=str(checkpoint_path))
            return result

        def training_step(self, model, inputs, *args, **kwargs):
            inputs = dict(inputs)
            samples = inputs.pop(SAMPLE_KEY)
            self._diagnostic_microbatch += 1
            _context.update(global_step=self.state.global_step,
                            microbatch=self._diagnostic_microbatch, samples=samples,
                            cuda_device=str(self.args.device))
            event("batch_begin", inputs=shapes(inputs))
            try:
                result = super().training_step(model, inputs, *args, **kwargs)
            except BaseException:
                event("batch_exception", traceback=traceback.format_exc())
                raise
            event("batch_end")
            return result

        def compute_loss(self, *args, **kwargs):
            event("forward_begin")
            try:
                result = super().compute_loss(*args, **kwargs)
            except BaseException:
                event("forward_exception", traceback=traceback.format_exc())
                raise
            event("forward_end")
            return result

    training.LLaVATrainer = DiagnosticTrainer
    _installed = True
    event("diagnostics_installed", checkpoint=str(checkpoint) if checkpoint is not None else None,
          cuda_launch_blocking=os.environ.get("CUDA_LAUNCH_BLOCKING"),
          cuda_memory_logging=os.environ.get("ABLAT_CUDA_MEMORY_LOG") == "1")
