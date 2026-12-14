"""Long-video training fixtures and audits for the ordinary run.sh entry."""

import json
from pathlib import Path


def prepare_training(config, directory):
    import cv2
    from ablation.run import write_json

    scores = json.loads(Path(config["pg_cache"]).read_text())
    samples = json.loads(Path(config["train_json"]).read_text())
    selected, seen = [], set()
    for sample in samples:
        video = sample.get("video", "")
        entry = scores.get(video)
        if video in seen or not entry or entry["num_queries"] < 64:
            continue
        if max(entry["pg_scores"]) < 0.6:
            continue
        if sum(len(turn["value"].split()) for turn in sample["conversations"]) > 180:
            continue
        capture = cv2.VideoCapture(str(Path(config["video_root"]) / video))
        readable, _ = capture.read()
        capture.release()
        if not readable:
            continue
        selected.append(sample)
        seen.add(video)
        if len(selected) == 16:
            break
    if len(selected) != 16:
        raise ValueError("Need 16 readable long training videos with cached PG scores")
    path = directory / "fixtures/train_samples.json"
    write_json(path, selected)
    write_json(directory / "fixtures/train_selection.json", [
        {"video": sample["video"], "pg_queries": scores[sample["video"]]["num_queries"]}
        for sample in selected
    ])
    return path


def check_training(folder, variant):
    from ablation.run import write_json
    from ablation.smoke import check_training as check_updates

    report = check_updates(folder, variant)
    diagnostics = sorted((folder / "diagnostics").glob("train_*"))[-1]
    manifest = json.loads((diagnostics / "runtime_manifest.json").read_text())
    assert manifest["environment"]["CUDA_LAUNCH_BLOCKING"] == "1"
    assert manifest["environment"]["ABLAT_CUDA_MEMORY_LOG"] == "1"
    resumed_from = (manifest.get("resume_state") or {}).get("global_step", 0)
    for rank in range(4):
        phases, frames, softmaxes, steps = set(), set(), set(), set()
        for path in diagnostics.glob(f"rank{rank}_*.jsonl"):
            with path.open() as stream:
                for line in stream:
                    record = json.loads(line)
                    phase = record["phase"]
                    phases.add(phase)
                    if phase == "worker_entry":
                        assert record["cuda_launch_blocking"] == "1"
                        assert record["cuda_memory_logging"] is True
                    if phase == "train_begin":
                        assert record["global_step"] == record["deepspeed_global_steps"] == resumed_from
                        assert record["scheduler"]["last_epoch"] == resumed_from
                    if phase == "batch_begin":
                        frames.update(image["shape"][0] for image in record["inputs"]["images"])
                    if phase.startswith("siglip_softmax_"):
                        softmaxes.add(phase)
                    if phase == "optimizer_step_end":
                        steps.add(record["global_step"])
        assert {"worker_entry", "train_begin", "forward_end", "backward_end", "train_end"} <= phases
        assert 64 in frames, (rank, frames)
        assert {"siglip_softmax_call", "siglip_softmax_before", "siglip_softmax_after"} <= softmaxes
        assert steps == set(range(resumed_from + 1, 3)), (rank, steps)
        if resumed_from:
            assert "rng_restored" in phases
        assert all(not path.stat().st_size for path in diagnostics.glob(f"rank{rank}_*.fault.log"))
    report.update(status="passed", frames_upbound=64, dataloader_workers=4,
                  cuda_sync=True, memory_log=True, diagnostics=str(diagnostics),
                  resumed_from=resumed_from, optimizer_steps_this_attempt=2 - resumed_from)
    write_json(folder / "training_passed.json", report)
    return report
