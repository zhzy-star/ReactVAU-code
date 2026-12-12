"""Explicit four-GPU, real-model smoke suite. All metrics are fixture-only."""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval_utils/vad")]

from ablation.run import (configuration, digest, evaluation_command, execute,
                          input_fingerprints, launcher, preflight, timestamp,
                          training_command, validate_checkpoint, write_json)
from ablation.variants import VARIANTS, specification


def replace(command, flag, value):
    command[command.index(flag) + 1] = str(value)


def prepare_training(config, directory):
    import cv2
    samples = json.loads(Path(config["train_json"]).read_text())
    scores = json.loads(Path(config["pg_cache"]).read_text())
    selected, seen = [], set()
    for prefix in ("ucf-crime", "xd-violence"):
        count = 0
        for sample in samples:
            video = sample.get("video", "")
            entry = scores.get(video)
            if not video.startswith(prefix) or video in seen or not entry:
                continue
            if not 18 <= entry["num_queries"] <= 28 or max(entry["pg_scores"]) < 0.6:
                continue
            if sum(len(turn["value"].split()) for turn in sample["conversations"]) > 180:
                continue
            path = Path(config["video_root"]) / video
            capture = cv2.VideoCapture(str(path))
            readable, _ = capture.read()
            capture.release()
            if not readable:
                continue
            selected.append(sample)
            seen.add(video)
            count += 1
            if count == 8:
                break
        if count != 8:
            raise ValueError(f"Need eight readable 18-28s, high-PG training videos from {prefix}")
    path = directory / "fixtures/train_samples.json"
    write_json(path, selected)
    write_json(directory / "fixtures/train_selection.json", [
        {"video": sample["video"], "pg_queries": scores[sample["video"]]["num_queries"],
         "pg_peak": max(scores[sample["video"]]["pg_scores"])} for sample in selected
    ])
    return path


def prepare_vad(directory):
    import cv2
    import numpy as np
    sizes = {f"fixture{index}": count for index, count in enumerate((4, 8, 68, 76))}
    dataset_root = directory / "fixtures/vad"
    annotation_root = dataset_root / "raw_annotations"
    annotation_root.mkdir(parents=True, exist_ok=True)
    for dataset in ("ucf-crime", "xd-violence"):
        videos = dataset_root / "videos" / dataset / "videos/test"
        videos.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, (name, count) in enumerate(sizes.items()):
            video = videos / f"{name}.mp4"
            if not video.exists():
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (128, 128))
                assert writer.isOpened()
                for frame_index in range(count):
                    frame = np.full((128, 128, 3), 35 + index * 40, dtype=np.uint8)
                    x = (frame_index * 5) % 90
                    cv2.rectangle(frame, (x, 32), (x + 28, 86), (220, 60, 160), -1)
                    writer.write(frame)
                writer.release()
            start, end = 1, max(2, count // 2)
            if dataset == "ucf-crime":
                rows.append(f"{name}.mp4 Abuse {start} {end} -1 -1")
            else:
                rows.append(f"{name} {start} {end}")
        prefix = "ucf" if dataset == "ucf-crime" else "xd"
        (annotation_root / f"{prefix}_database_test_anno.txt").write_text("\n".join(rows) + "\n")
    return dataset_root, sizes


def check_training(folder, variant):
    audits = [json.loads((folder / f"train_audit/training_rank{rank}.json").read_text()) for rank in range(4)]
    memory = [json.loads((folder / f"train_audit/memory_rank{rank}.json").read_text()) for rank in range(4)]
    assert all(audit["status"] == "passed" and audit["global_step"] == 2 for audit in audits)
    for branch, enabled in VARIANTS[variant].items():
        retained = sum(audit["retained_tokens"][branch] for audit in memory)
        assert (retained > 0) == enabled, (variant, branch, retained)
    validate_checkpoint(folder / "slow")
    return {"world_size": 4, "optimizer_steps": 2, "all_ranks_updated_and_synchronized": True,
            "finite_losses": audits[0]["finite_losses"],
            "peak_allocated_mb": [audit["peak_allocated_mb"] for audit in audits]}


def check_eval(folder, dataset, variant, sizes, baseline=None):
    paths = sorted((folder / "vad" / dataset).glob("*/reactvau-*/summary.json"))
    if not paths:
        raise AssertionError(f"No VAD summary: {variant}/{dataset}")
    path = paths[-1]
    summary = json.loads(path.read_text())
    videos = json.loads((path.parent / "video_results.json").read_text())
    assert summary["smoke_test"] is True
    assert summary["world_size"] == 4 and summary["num_videos"] == 4 and summary["num_failed_videos"] == 0
    assert set(videos) == set(sizes)
    assert summary["total_queries"] == summary["total_triggers"] == sum(sizes.values()) // 4
    assert summary["total_frames"] == sum(sizes.values())
    assert [row["num_videos"] for row in summary["rank_stats"]] == [1, 1, 1, 1]
    assert len(summary["memory_audits"]) == 4
    for branch, enabled in VARIANTS[variant].items():
        retained = sum(audit["retained_tokens"][branch] for audit in summary["memory_audits"])
        assert (retained > 0) == enabled, (variant, dataset, branch, retained)
    if variant == "wo_current":
        assert sum(audit["empty_reads"] for audit in summary["memory_audits"]) >= 4
        assert summary["timing"]["rt_anomaly_encode_avg_ms"] == 0
    for record in videos.values():
        assert all(math.isfinite(value) and 0 <= value <= 1 for value in record["query_scores"])
    if baseline:
        import numpy as np
        for video in sizes:
            np.testing.assert_allclose(videos[video]["paligemma_scores"], baseline[video]["paligemma_scores"], rtol=0, atol=1e-6)
    return {"status": "passed", "summary": str(path), "videos": 4,
            "queries": summary["total_queries"], "triggers": summary["total_triggers"],
            "empty_visual_reads": sum(audit["empty_reads"] for audit in summary["memory_audits"])}, videos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    directory = (args.run_dir or ROOT / "ablation/runs" / f"smoke_{timestamp()}").resolve()
    if not directory.is_relative_to((ROOT / "ablation/runs").resolve()):
        parser.error("Keep smoke artifacts under ablation/runs/")
    directory.mkdir(parents=True, exist_ok=True)
    config = configuration()
    env = dict(os.environ)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    report = {"status": "running", "purpose": "smoke_only_not_benchmark", "run_dir": str(directory), "variants": {}}
    report_path = directory / "smoke_report.json"
    write_json(report_path, report)
    try:
        preflight(config, True, ["ucf-crime", "xd-violence"])
        write_json(directory / "reference_inputs.json", {"config": config, "sha256": input_fingerprints(config, True)})
        checks = directory / "memory_checks"
        if not all((checks / f"checks_rank{rank}.json").is_file() for rank in range(4)):
            execute(launcher(config, "smoke_checks.py") + ["--output", str(checks)], directory / "memory_checks.log", env)
        assert all(json.loads((checks / f"checks_rank{rank}.json").read_text())["status"] == "passed" for rank in range(4))
        report["memory_checks"] = "passed_on_all_four_gpus"
        training_json = prepare_training(config, directory)
        dataset_root, sizes = prepare_vad(directory)
        train_config = copy.deepcopy(config)
        train_config.update(train_json=str(training_json), max_steps=2)
        eval_config = copy.deepcopy(config)
        eval_config.update(dataset_root=str(dataset_root), pool_threshold=0.0,
                           thresholds={"ucf-crime": 0.0, "xd-violence": 0.0})
        write_json(directory / "smoke_protocol.json", {"training": train_config, "evaluation": eval_config,
                   "note": "Real training videos and cached PG. Synthetic VAD fixtures with forced triggers/Pool; no benchmark conclusions."})
        baselines = {}
        for variant in VARIANTS:
            print(f"\nSMOKE VARIANT: {variant}", flush=True)
            folder = directory / variant
            slow = folder / "slow"
            metadata = {"specification": specification(variant), "fast_adapter": config["fast_adapter"],
                        "pg_cache": config["pg_cache"], "slow_base": config["slow_base"], "seed": config["seed"],
                        "smoke_test": True, "run_manifest": str(directory / "reference_inputs.json")}
            metadata_path = slow / "memory_ablation.json"
            if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
                raise ValueError(f"Incompatible smoke checkpoint: {slow}")
            write_json(metadata_path, metadata)
            yaml = {"datasets": [{"json_path": str(training_json), "data_root": config["video_root"],
                     "sampling_strategy": "all", "media_type": "video", "video_read_type": "decord"}],
                    "pg_scores_path": config["pg_cache"]}
            import yaml as yaml_library
            (folder / "train_data.yaml").write_text(yaml_library.safe_dump(yaml))
            if not (folder / "training_passed.json").is_file():
                command = training_command(train_config, variant, folder)
                command.append("--ablation-smoke")
                for flag, value in (("--logging_steps", 1), ("--save_strategy", "no"),
                                    ("--report_to", "none"), ("--dataloader_num_workers", 0), ("--frames_upbound", 24)):
                    replace(command, flag, value)
                write_json(folder / "train_command.json", command)
                execute(command, folder / "logs/train.log", env)
                training = check_training(folder, variant)
                write_json(folder / "training_passed.json", training)
            training = check_training(folder, variant)
            report["variants"][variant] = {"training": training, "vad": {}}
            write_json(report_path, report)
            for dataset in ("ucf-crime", "xd-violence"):
                existing = sorted((folder / "vad" / dataset).glob("*/reactvau-*/summary.json"))
                valid = False
                if existing:
                    try:
                        check_eval(folder, dataset, variant, sizes, baselines.get(dataset))
                        valid = True
                    except (AssertionError, KeyError, ValueError):
                        print(f"Retrying incomplete VAD attempt: {variant}/{dataset}", flush=True)
                if not valid:
                    command = evaluation_command(eval_config, variant, dataset, folder, timestamp())
                    command.append("--ablation-smoke")
                    write_json(folder / f"eval_{dataset}_command.json", command)
                    execute(command, folder / f"logs/eval_{dataset}.log", env)
                result, videos = check_eval(folder, dataset, variant, sizes, baselines.get(dataset))
                if variant == "full":
                    baselines[dataset] = videos
                report["variants"][variant]["vad"][dataset] = result
                write_json(report_path, report)
        report["status"] = "passed"
        report["completed_utc"] = timestamp()
        report["source_sha256"] = {path.name: digest(path) for path in sorted((ROOT / "ablation").glob("*.py"))}
        write_json(report_path, report)
        print(f"PASS: all five memory variants; 4-GPU training and both VAD datasets. Report: {report_path}", flush=True)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(report_path, report)
        raise


if __name__ == "__main__":
    main()
