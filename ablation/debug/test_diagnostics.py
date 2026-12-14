"""CPU checks: crash persistence, worker isolation, and unchanged training inputs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class DiagnosticTests(unittest.TestCase):
    def test_normal_environment_and_bounded_source_upgrade(self):
        from ablation.debug.runtime import (DIAGNOSTIC_SOURCE_UPGRADE, training_environment,
                                            validate_sources)
        original = {"CUDA_LAUNCH_BLOCKING": "0", "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}
        enabled = training_environment(original)
        self.assertEqual(enabled["CUDA_LAUNCH_BLOCKING"], "1")
        self.assertEqual(enabled["ABLAT_CUDA_MEMORY_LOG"], "1")
        self.assertEqual(original["CUDA_LAUNCH_BLOCKING"], "0")
        disabled = training_environment(enabled, cuda_sync=False, memory_log=False)
        self.assertEqual(disabled["CUDA_LAUNCH_BLOCKING"], "0")
        self.assertEqual(disabled["ABLAT_CUDA_MEMORY_LOG"], "0")
        before = {name: pair[0] for name, pair in DIAGNOSTIC_SOURCE_UPGRADE.items()}
        after = {name: pair[1] for name, pair in DIAGNOSTIC_SOURCE_UPGRADE.items()}
        from ablation.run import ROOT, digest
        for name in after:
            self.assertEqual(digest(ROOT / name), after[name], f"Update the pinned diagnostic upgrade for {name}")
        before["llava/train/train.py"] = after["llava/train/train.py"] = "unchanged"
        self.assertEqual(set(validate_sources(before, after)), set(DIAGNOSTIC_SOURCE_UPGRADE))
        for name in after:
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_sources(before, dict(after, **{name: "unexpected-edit"}))
        with self.assertRaises(ValueError):
            validate_sources(before, dict(after, added="unexpected-file"))

    def test_sync_environment_is_explicit_and_preserves_other_settings(self):
        from ablation.debug.resume import diagnostic_environment
        original = {"CUDA_LAUNCH_BLOCKING": "0", "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}
        enabled = diagnostic_environment(original, cuda_sync=True, memory_log=True)
        self.assertEqual(enabled["CUDA_LAUNCH_BLOCKING"], "1")
        self.assertEqual(enabled["ABLAT_CUDA_MEMORY_LOG"], "1")
        self.assertEqual(enabled["PYTORCH_CUDA_ALLOC_CONF"], original["PYTORCH_CUDA_ALLOC_CONF"])
        self.assertEqual(original["CUDA_LAUNCH_BLOCKING"], "0")
        self.assertNotIn("ABLAT_CUDA_MEMORY_LOG", original)
        self.assertEqual(diagnostic_environment(original), original)

    def test_fatal_signal_preserves_stack_and_last_event(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, ABLAT_DIAGNOSTIC_DIR=directory, RANK="2")
            code = """
import os, resource, signal
from ablation.debug.diagnostics import event
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
event('batch_begin', global_step=4944, samples=[{'video': 'example.mp4'}])
os.kill(os.getpid(), signal.SIGSEGV)
"""
            child = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True)
            self.assertEqual(child.returncode, -11)
            faults = list(Path(directory).glob("rank2_*.fault.log"))
            self.assertEqual(len(faults), 1)
            self.assertIn("Segmentation fault", faults[0].read_text())
            self.assertIn('File "<string>"', faults[0].read_text())
            record = json.loads(next(Path(directory).glob("*.jsonl")).read_text())
            self.assertEqual(record["global_step"], 4944)
            self.assertEqual(record["samples"][0]["video"], "example.mp4")

    def test_workers_collator_and_real_cpu_training_step(self):
        # Install in a subprocess so runtime monkey patches cannot leak to
        # another test or a subsequent real training invocation.
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, ABLAT_DIAGNOSTIC_DIR=directory, RANK="0", ABLAT_CUDA_MEMORY_LOG="1")
            code = """
import json, os
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader
import llava.train.train as training
import llava.train.llava_trainer as trainer_module
from transformers import TrainingArguments
from ablation.debug import diagnostics
from llava.model.multimodal_encoder.siglip_encoder import SigLipAttention, SigLipVisionConfig

directory = Path(os.environ['ABLAT_DIAGNOSTIC_DIR'])
(directory / 'trainer_state.json').write_text(json.dumps({'global_step': 4500}))

def synthetic_get_item(self, i):
    return {'input_ids': torch.tensor([1, 2, 3]), 'labels': torch.tensor([1, 2, 3]),
            'image': [(torch.zeros(1, 3, 2, 2), (2, 2), 'video')], 'id': i}

training.LazySupervisedDataset._get_item = synthetic_get_item
attention = SigLipAttention(SigLipVisionConfig(hidden_size=8, num_attention_heads=2)).eval()
hidden = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8) / 48
with torch.no_grad():
    reference = attention(hidden)[0]
rng_before = torch.get_rng_state().clone()
cuda_initialized_before = torch.cuda.is_initialized()
diagnostics.install()
installed_trainer = training.LLaVATrainer
diagnostics.install()
assert training.LLaVATrainer is installed_trainer  # no duplicate wrappers
with torch.no_grad():
    actual = attention(hidden)[0]
torch.testing.assert_close(actual, reference, rtol=0, atol=0)
assert torch.equal(rng_before, torch.get_rng_state())
assert torch.cuda.is_initialized() == cuda_initialized_before
# Other softmax callers must bypass the SigLIP-specific trace.
torch.nn.functional.softmax(torch.ones(2, 3), dim=-1)
dataset = training.LazySupervisedDataset.__new__(training.LazySupervisedDataset)
dataset.list_data_dict = [{'id': i, 'video': f'video_{i}.mp4'} for i in range(4)]
tokenizer = SimpleNamespace(padding_side='right', pad_token_id=0, model_max_length=16)
collator = training.DataCollatorForSupervisedDataset(tokenizer)
loader = DataLoader(dataset, batch_size=1, num_workers=2, collate_fn=collator,
                    worker_init_fn=trainer_module.seed_worker)
batches = list(loader)
assert [b[diagnostics.SAMPLE_KEY][0]['index'] for b in batches] == list(range(4))
worker_files = list(directory.glob('*.fault.log'))
assert len(worker_files) == 3, worker_files  # parent + two workers

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
    def forward(self, input_ids, labels, attention_mask, images, image_sizes, modalities):
        return {'loss': (self.weight * input_ids.float()).mean()}

model = Model()
args = TrainingArguments(output_dir=str(directory / 'output'), use_cpu=True,
                         report_to=[], remove_unused_columns=False)
trainer = training.LLaVATrainer(model=model, args=args)
trainer.state.global_step = 4500
result = trainer.training_step(model, batches[0])
torch.testing.assert_close(result, torch.tensor(2.0))
torch.testing.assert_close(model.weight.grad, torch.tensor(2.0))
records = [json.loads(line) for p in directory.glob('*.jsonl') for line in p.read_text().splitlines()]
start = next(r for r in records if r['phase'] == 'batch_begin')
assert start['samples'][0]['video'] == 'video_0.mp4'
assert start['inputs']['input_ids']['shape'] == [1, 3]
assert diagnostics.SAMPLE_KEY not in start['inputs']
assert start['cuda_memory'] == {'device': 'cpu'}
softmax_before = [r for r in records if r['phase'] == 'siglip_softmax_before']
softmax_after = [r for r in records if r['phase'] == 'siglip_softmax_after']
assert len(softmax_before) == len(softmax_after) == 1
assert softmax_before[0]['input']['shape'] == [2, 2, 3, 3]
assert softmax_before[0]['cuda_memory'] == {'device': 'cpu'}
phases = [r['phase'] for r in records if r['pid'] == os.getpid()]
for phase in ['forward_begin', 'forward_end', 'backward_begin', 'backward_end', 'batch_end']:
    assert phase in phases, phase

# Fresh runs must stay fresh; automatic and explicit resumes must keep the
# selected checkpoint and expected step, without invoking model restoration here.
from unittest.mock import patch
parent = type(trainer).__mro__[1]
checkpoint = Path(args.output_dir) / 'checkpoint-7'
checkpoint.mkdir(parents=True)
(checkpoint / 'trainer_state.json').write_text(json.dumps({'global_step': 7}))
with patch.object(parent, 'train', return_value='trained') as train_call:
    assert trainer.train() == 'trained'
    assert trainer._diagnostic_expected_step == 0
    assert trainer._diagnostic_checkpoint is None
    train_call.assert_called_with(None)
    trainer.train(resume_from_checkpoint=True)
    assert trainer._diagnostic_expected_step == 7
    train_call.assert_called_with(str(checkpoint))
    trainer.train(resume_from_checkpoint=str(checkpoint))
    train_call.assert_called_with(str(checkpoint))

# Verify a runtime method wrapper leaves tensor values and RNG unchanged.
class Identity:
    def forward(self, x): return x
diagnostics.traced_method(Identity, 'forward', 'identity')
x = torch.arange(6).reshape(2, 3)
rng = torch.get_rng_state().clone()
assert Identity().forward(x) is x
assert torch.equal(rng, torch.get_rng_state())
print('CPU integration passed')
"""
            child = subprocess.run([sys.executable, "-B", "-c", code], env=env,
                                   capture_output=True, text=True, timeout=120)
            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
            self.assertIn("CPU integration passed", child.stdout)

    def test_missing_optimizer_shard_is_rejected(self):
        import torch
        from safetensors.torch import save_file
        from ablation.debug.resume import validate_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint-4500"
            tag = checkpoint / "global_step4500"
            tag.mkdir(parents=True)
            (checkpoint / "latest").write_text(tag.name)
            (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 4500}))
            save_file({"lora_A": torch.ones(1)}, checkpoint / "adapter_model.safetensors")
            torch.save({"global_steps": 4500, "dp_world_size": 4,
                        "lr_scheduler": {"last_epoch": 4500},
                        "module": {"mm_projector.weight": torch.ones(1)}}, tag / "mp_rank_00_model_states.pt")
            for rank in range(4):
                torch.save(dict.fromkeys(("python", "numpy", "cpu", "cuda"), 1),
                           checkpoint / f"rng_state_{rank}.pth")
            with self.assertRaises(FileNotFoundError):
                validate_checkpoint(checkpoint, 4)


if __name__ == "__main__":
    unittest.main()
