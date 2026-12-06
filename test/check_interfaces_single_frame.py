"""Check the ablation's sampling, image/token shapes, and optional GPU training.

Run in the existing ReactVAU environment:
    python -B test/check_interfaces_single_frame.py
    python -B test/check_interfaces_single_frame.py --gpu-smoke --num-gpus 4

All generated files are retained below test/artifacts/single_frame/.
The GPU smoke test performs two real optimizer steps at global batch 32,
checks that all ranks see disjoint samples and synchronized gradients, and
then reloads the adapter
through the production precompute scorer. Synthetic images are interface
fixtures; their metrics must not be reported as benchmark results.
"""

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vad"), str(ROOT / "eval_utils/vad"),
               str(ROOT / "eval_utils/hivau")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor

from vad import generate_paligemma_train_data as control
from vad import generate_paligemma_train_data_single_frame as generator
from vad import train_paligemma_vad_384_single_frame as stage1
from vad.get_prompt_single_frame import get_single_frame_prompt
from vad.input_single_frame import (
    create_single_frame_image, input_metadata, validate_batch, validate_sampling,
    validate_score_entries,
)


def expect_error(callback):
    try:
        callback()
    except ValueError:
        return
    raise AssertionError("Expected incompatible input to be rejected")


def check_interfaces(destination):
    frames = [Image.new("RGB", (96, 64), c) for c in
              ((255, 0, 0), (0, 255, 0), (0, 0, 255), (233, 157, 29))]
    expected = frames[-1].resize((384, 384), Image.Resampling.LANCZOS)
    single = generator.create_single_frame_training_image(frames)
    assert single.mode == "RGB" and single.size == (384, 384)
    assert np.array_equal(np.asarray(single), np.asarray(expected))
    assert generator.create_single_frame_training_image(frames[:3]) is None
    assert generator.create_single_frame_training_image(frames[:3] + [None]) is None
    assert create_single_frame_image([]) is None
    assert create_single_frame_image([frames[0].convert("L")]).mode == "RGB"
    expect_error(lambda: create_single_frame_image(frames, 448))
    expect_error(lambda: validate_sampling(4, 1))
    for interval, span in (((0, 99), 1.), ((30, 85), 2.)):
        assert generator.sample_frames_with_stride(interval, .5, span, 30) == \
            control.sample_frames_with_stride(interval, .5, span, 30)
    assert generator.sample_uniform_frames(300, 5, 30, 2.) == \
        control.sample_uniform_frames(300, 5, 30, 2.)

    modules = [importlib.import_module(name) for name in (
        "scripts.precompute.precompute_pg_scores_single_frame",
        "eval_utils.vad.eval_paligemma_detection_single_frame",
        "eval_utils.vad.eval_reactvau_detection_single_frame",
        "eval_utils.hivau.eval_reactvau_hivau_single_frame",
        "eval_utils.hivau.reactvau_inference_single_frame",
    )]
    for module in modules:
        assert module.create_single_frame_image is create_single_frame_image
        assert module.get_single_frame_prompt() == get_single_frame_prompt()

    # A full four-frame group plus a partial tail (indices 0,3,6,9; 12).
    video = destination / "tail.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 12, (96, 64))
    assert writer.isOpened()
    for index in range(14):
        writer.write(np.full((64, 96, 3), (index * 13, index * 7, index * 3), np.uint8))
    writer.release()
    precompute, fast = modules[:2]
    images, meta = precompute.read_video_single_frames(str(video), 384)
    detector = object.__new__(fast.PaliGemmaAnomalyDetector)
    detector.image_size = 384
    captured = []

    def fake_score(batch, prompt):
        captured.extend(batch)
        return [.2, .8][:len(batch)], [""] * len(batch)

    detector._batch_score_from_logits = fake_score
    result = detector.detect_video_streaming(str(video), get_single_frame_prompt(), batch_size=2)
    assert result["query_frame_indices"] == [[0, 3, 6, 9], [12]]
    assert result["num_queries"] == 2 and len(result["frame_scores"]) == 14
    assert result["segment_scores"] == [.2] * 4 + [.8]
    assert meta["sample_interval"] == 3
    assert len(images) == len(captured) == 2
    for actual, other in zip(images, captured):
        assert np.array_equal(np.asarray(actual), np.asarray(other))
    cap = cv2.VideoCapture(str(video))
    for image, index in zip(images, (9, 12)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        assert ok
        expected = create_single_frame_image([Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))])
        assert np.array_equal(np.asarray(image), np.asarray(expected))
    cap.release()

    # Generate training records via the actual new generator, not by cropping SGF.
    data = []
    processor_impl = generator.VideoProcessor(generator.UCF_CRIME_CONFIG,
                                             str(destination / "train_images"), "", "")
    for label in (False, True):
        for number in range(6):
            video_name = f"{'Anomaly' if label else 'Normal'}{number:03d}"
            output = destination / "train_images" / video_name
            output.mkdir(parents=True)
            sample = processor_impl._create_sample_from_frames(
                frames, video_name, str(output), label, [])
            assert sample and sample["input_mode"] == "single_frame"
            data.append(sample)
    train, val, _ = stage1.split_data_by_video(data)
    assert len(train) == 2 and len(val) == 10
    # Exactly 64 training samples support two complete global batches of 32.
    # Keep one image per validation video to make the real-model test short.
    for item in train:
        video_name = item["image"].split('/')[1]
        output = destination / "train_images" / video_name
        for _ in range(31):
            data.append(processor_impl._create_sample_from_frames(
                frames, video_name, str(output), item["suffix"] == "Yes", []))
    train, val, _ = stage1.split_data_by_video(data)
    assert len(train) == 64 and len(val) == 10
    data_path = destination / "combined_train_binary.json"
    data_path.write_text(json.dumps(data, indent=2))
    assert not ({x["image"].split('/')[1] for x in train} &
                {x["image"].split('/')[1] for x in val})

    model_path = os.environ.get("PALIGEMMA_MODEL_PATH", str(ROOT / "ckpt/paligemma2-3b-mix-448"))
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    processor.image_processor.size = {"height": 384, "width": 384}
    processor.image_processor.image_seq_length = 729
    processor.image_seq_length = 729
    dataset = stage1.VADDataset(data, processor, str(destination), split_name="contract")
    sample = dataset[0]
    batch = stage1.VADDataCollator()([sample, dataset[1]])
    validate_batch(batch, processor.tokenizer.convert_tokens_to_ids("<image>"))
    assert batch["pixel_values"].shape == (2, 3, 384, 384)
    assert sample["input_ids"].shape == sample["labels"].shape == sample["attention_mask"].shape
    mask = sample["labels"] != -100
    assert mask.any() and (sample["token_type_ids"][mask] == 1).all()
    runtime_batch = processor(text=["<image>" + get_single_frame_prompt()], images=[single], return_tensors="pt")
    assert torch.equal(runtime_batch["pixel_values"][0], sample["pixel_values"])
    expect_error(lambda: stage1.VADDataset([{"image": data[0]["image"], "suffix": "No"}],
                                         processor, str(destination), split_name="bad"))
    good_entry = {**input_metadata(), "pg_scores": [.2, .8], "num_queries": 2}
    validate_score_entries({"video": good_entry})
    expect_error(lambda: validate_score_entries({"video": {"pg_scores": [.2], "num_queries": 1}}))
    expect_error(lambda: validate_score_entries({"video": {**good_entry, "num_queries": 1}}))
    return {"sampling_and_balance": "matched to SGF", "tail_group_indices": [[0, 3, 6, 9], [12]],
            "pixel_values": list(batch["pixel_values"].shape), "image_tokens": 729,
            "sequence_length": int(sample["input_ids"].shape[0]),
            "train_runtime_pixels_identical": True, "data_path": str(data_path)}


def gpu_smoke(destination, report, num_gpus):
    grad_accum = 32 // (num_gpus * 2)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get(
                   "CUDA_VISIBLE_DEVICES", ",".join(map(str, range(num_gpus)))),
               NPROC_PER_NODE=str(num_gpus), DATA_PATH=report["data_path"], IMAGE_ROOT=str(destination),
               OUTPUT_DIR=str(destination / "outputs"), BATCH_SIZE="2", GRAD_ACCUM=str(grad_accum),
               MAX_STEPS="2", LOGGING_STEPS="1", SAVE_STEPS="1", EVAL_STEPS="1",
               SMOKE_AUDIT="True", DATALOADER_NUM_WORKERS="2", EVAL_BATCH_SIZE="1",
               TMPDIR=str(ROOT / "test/artifacts/sf_tmp"),
               WARMUP_RATIO="0", REPORT_TO="none", STAGE1_RUNTIME_ROOT_SINGLE_FRAME=str(destination / "runtime"))
    log = destination / "training_launcher.log"
    print(f"Running {num_gpus} GPUs, global batch 32, two optimizer steps; log: {log}", flush=True)
    with log.open("w") as handle:
        subprocess.run(["bash", str(ROOT / "scripts/train/finetune-vad/train_paligemma_vad_384_single_frame.sh")],
                       env=env, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=600)
    runs = list((destination / "outputs").glob("training_*"))
    assert len(runs) == 1
    run = runs[0]
    audits = [json.loads((run / f"audit.rank{rank}.json").read_text())
              for rank in range(num_gpus)]
    shards = []
    for rank, audit in enumerate(audits):
        assert audit["rank"] == rank and audit["device"] == f"cuda:{rank}"
        assert audit["global_step"] == audit["gradient_checks"] == 2
        assert all(value > 0 for value in audit["parameter_updates"].values())
        assert audit["train_samples"] == 64 and audit["val_samples"] == 10
        shard = set(audit["train_indices"])
        assert len(audit["train_indices"]) == len(shard) == 64 // num_gpus
        assert all(not shard & previous for previous in shards)
        shards.append(shard)
    assert set().union(*shards) == set(range(64))
    for key in ("run_dir", "train_digest", "val_digest", "parameter_updates"):
        assert all(audit[key] == audits[0][key] for audit in audits)
    config = json.loads((run / "training_config.json").read_text())
    assert config["global_batch_size"] == 32
    assert config["training_args"]["per_device_train_batch_size"] == 2
    assert config["training_args"]["gradient_accumulation_steps"] == grad_accum
    assert all((run / f"checkpoint-{step}/adapter_model.safetensors").is_file()
               for step in (1, 2))
    summary = json.loads((run / "metrics_summary.json").read_text())
    assert np.isfinite(summary["train_metrics"]["train_loss"])
    from scripts.precompute.precompute_pg_scores_single_frame import PaliGemmaScorer
    scorer = PaliGemmaScorer(
        os.environ.get("PALIGEMMA_MODEL_PATH", str(ROOT / "ckpt/paligemma2-3b-mix-448")),
        str(run), device="cuda:0", gpu_ids=[0], image_size=384,
        streamforest_weights_path=os.environ.get("PALIGEMMA_SF_WEIGHTS", str(ROOT / "ckpt/extracted_weights/streamforest_vision_encoder_with_prefix.safetensors")))
    image = Image.open(destination / json.loads(Path(report["data_path"]).read_text())[0]["image"]).convert("RGB")
    visual_batch = scorer.processor(text=["<image>" + get_single_frame_prompt()],
                                    images=[image], return_tensors="pt")
    with torch.inference_mode():
        features = scorer.model.get_image_features(
            visual_batch["pixel_values"].to("cuda:0", torch.bfloat16))
    assert features.shape == (1, 729, scorer.model.config.text_config.hidden_size)
    scores = scorer.batch_score_frames([image], get_single_frame_prompt(), batch_size=2)
    assert len(scores) == 1 and np.isfinite(scores).all() and 0 <= scores[0] <= 1
    # Exercise the other production scoring interfaces against the reloaded model.
    for module_name in ("eval_utils.vad.eval_paligemma_detection_single_frame",
                        "eval_utils.vad.eval_reactvau_detection_single_frame",
                        "eval_utils.hivau.eval_reactvau_hivau_single_frame",
                        "eval_utils.hivau.reactvau_inference_single_frame"):
        module = importlib.import_module(module_name)
        cls = getattr(module, "PaliGemmaAnomalyDetector", None) or module.PaliGemmaDetector
        detector = object.__new__(cls)
        detector.__dict__.update(scorer.__dict__)
        if hasattr(detector, "_batch_score_from_logits"):
            actual, _ = detector._batch_score_from_logits([image], get_single_frame_prompt())
        else:
            actual = detector.batch_score_frames([image], get_single_frame_prompt())
        assert len(actual) == 1 and np.isfinite(actual).all() and 0 <= actual[0] <= 1
    return {"run_dir": str(run), "world_size": num_gpus, "global_batch_size": 32,
            "optimizer_steps": 2, "samples_per_rank": 64 // num_gpus,
            "disjoint_sample_shards": True, "rank_audits": audits,
            "gradient_checks": audits[0]["gradient_checks"],
            "parameter_updates": audits[0]["parameter_updates"], "reloaded_scores": scores,
            "projected_features": list(features.shape),
            "all_fast_scoring_interfaces": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-smoke", action="store_true")
    parser.add_argument("--num-gpus", type=int, choices=(1, 2, 4), default=4)
    args = parser.parse_args()
    destination = ROOT / "test/artifacts/single_frame" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True)
    report = {"status": "running"}
    try:
        report["interfaces"] = check_interfaces(destination)
        if args.gpu_smoke:
            report["gpu_smoke"] = gpu_smoke(destination, report["interfaces"], args.num_gpus)
        report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", error=repr(error))
        raise
    finally:
        (destination / "report.json").write_text(json.dumps(report, indent=2))
        print(f"Report: {destination / 'report.json'}", flush=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
