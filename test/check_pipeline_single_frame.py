"""Check dataset selection and orchestration using lightweight mock stages.

No training, GPU work, or real dataset writes occur in this test.
Run: conda run -n ReactVAU python -B test/check_pipeline_single_frame.py
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_pipeline_single_frame.sh"


def invoke(args, env=None, ok=True):
    result = subprocess.run(["bash", str(SCRIPT), *args], cwd=ROOT, env=env,
                            text=True, capture_output=True, timeout=30)
    if (result.returncode == 0) != ok:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout + result.stderr


DRIVER = '''import json, os, sys
from pathlib import Path
from PIL import Image
from vad.input_single_frame import input_metadata
stage = sys.argv[1]
event = {"stage": stage, "dataset": os.environ.get("DATASET"),
         "adapter": os.environ.get("PALIGEMMA_LORA_PATH_SINGLE_FRAME"),
         "slow": os.environ.get("STREAMFOREST_MODEL_PATH"),
         "output": os.environ.get("OUTPUT_PATH")}
with open(os.environ["MOCK_EVENTS"], "a") as handle:
    handle.write(json.dumps(event) + "\\n")
if os.environ.get("MOCK_FAIL_STAGE") == stage:
    sys.exit(23)
if stage == "data":
    p = Path(os.environ["VAD_TRAIN_ROOT_SINGLE_FRAME"])
    (p / "train_images/video").mkdir(parents=True)
    Image.new("RGB", (384, 384)).save(p / "train_images/video/one.png")
    (p / "combined_train_binary.json").write_text(json.dumps([
        {"image": "train_images/video/one.png", "suffix": "No", **input_metadata()}]))
elif stage == "train_fast":
    p = Path(os.environ["OUTPUT_DIR"]) / "training_mock"
    p.mkdir(parents=True)
    for name in ("adapter_config.json", "preprocessor_config.json", "metrics_summary.json"):
        (p / name).write_text("{}")
    (p / "adapter_model.safetensors").touch()
    (p / "training_config.json").write_text(json.dumps(input_metadata()))
elif stage == "precompute":
    p = Path(os.environ["PG_SCORES_PATH_SINGLE_FRAME"])
    p.write_text(json.dumps({"test.mp4": {**input_metadata(),
        "pg_scores": [0.2], "num_queries": 1,
        "adapter_path": os.path.realpath(os.environ["PALIGEMMA_LORA_PATH_SINGLE_FRAME"])}}))
elif stage == "train_slow":
    p = Path(os.environ["OUTPUT_DIR"])
    p.mkdir(parents=True)
    for name in ("adapter_config.json", "non_lora_trainables.bin"):
        (p / name).touch()
else:
    Path(os.environ["OUTPUT_PATH"]).mkdir(parents=True)
'''


def mock_environment(base):
    project = base / "project with spaces"
    project.mkdir()
    (project / "vad").mkdir()
    shutil.copy(ROOT / "vad/input_single_frame.py", project / "vad/input_single_frame.py")
    # The preflight check sees four fake GPUs; stage scripts never load a model.
    (project / "torch.py").write_text(
        'class cuda:\n    is_available = staticmethod(lambda: True)\n'
        '    device_count = staticmethod(lambda: 4)\n')
    (project / "driver.py").write_text(DRIVER)
    dataset = base / "dataset"
    (dataset / "raw_annotations").mkdir(parents=True)
    (dataset / "instruction").mkdir()
    for prefix in ("ucf", "xd"):
        for suffix in ("train.json", "test_anno.txt"):
            (dataset / f"raw_annotations/{prefix}_database_{suffix}").write_text("{}")
    train_json = dataset / "instruction/merge_instruction_train_final.json"
    train_json.write_text('[{"video": "test.mp4"}]')
    (dataset / "instruction/merge_instruction_test_final.jsonl").touch()
    conda = base / "conda/bin"
    conda.mkdir(parents=True)
    (conda / "activate").write_text("return 0\n")
    ckpt = project / "ckpt"
    (ckpt / "paligemma2-3b-mix-448").mkdir(parents=True)
    (ckpt / "StreamForest-Qwen2-7B_Siglip").mkdir()
    weights = ckpt / "vision.safetensors"
    weights.touch()
    stages = {
        "gen_data/gen_train_data_single_frame.sh": "data",
        "train/finetune-vad/train_paligemma_vad_384_single_frame.sh": "train_fast",
        "eval/run_eval_paligemma_detect_single_frame.sh": "fast_eval",
        "precompute/precompute_pg_scores_single_frame.sh": "precompute",
        "train/finetune-hivau/finetune_reactvau_single_frame.sh": "train_slow",
        "eval/run_eval_reactvau_detect_single_frame.sh": "full_eval",
        "eval/run_eval_reactvau_hivau_single_frame.sh": "hivau_eval",
    }
    for path, stage in stages.items():
        script = project / "scripts" / path
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(f'#!/bin/bash\nexec python "${{REACTVAU_ROOT}}/driver.py" {stage}\n')
    env = dict(os.environ, REACTVAU_ROOT=str(project), CKPT_ROOT=str(ckpt),
               CONDA_BASE=str(conda.parent), HIVAU_ROOT=str(dataset),
               HIVAU_VIDEO_ROOT=str(dataset / "videos"), HIVAU_TRAIN_JSON=str(train_json),
               PALIGEMMA_MODEL_PATH=str(ckpt / "paligemma2-3b-mix-448"),
               PALIGEMMA_SF_WEIGHTS=str(weights), STREAMFOREST_MODEL_BASE=str(ckpt / "StreamForest-Qwen2-7B_Siglip"),
               VAD_TRAIN_ROOT_SINGLE_FRAME=str(project / "data_single_frame"),
               PALIGEMMA_TRAIN_ROOT_SINGLE_FRAME=str(ckpt / "fast_single_frame"),
               CUDA_VISIBLE_DEVICES="0,1,2,3", NPROC_PER_NODE="4",
               MOCK_EVENTS=str(base / "events.jsonl"),
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
               PYTHONPATH=str(project))
    env.pop("REACTVAU_CONFIG", None)
    return env


def main():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
    with tempfile.TemporaryDirectory(prefix="single_frame_pipeline_") as tmp:
        base = Path(tmp)
        for selection in ("ucf-crime", "xd-violence", "both", "none"):
            target = base / f"dry_{selection}"
            output = invoke(["--dataset", selection, "--dry-run", "--run-dir", str(target)])
            for dataset in ("ucf-crime", "xd-violence"):
                assert (f"[03_fast_eval_{dataset}]" in output) == (selection in (dataset, "both"))
            assert "4 x 2 x 4 = 32" in output
            assert not target.exists(), "Dry-run created output files"
        output = invoke(["--fast-adapter", "/some adapter/training_one", "--dataset", "xd-violence", "--dry-run"])
        assert "[01_generate_data]" not in output and "[02_train_fast]" not in output
        assert "[03_fast_eval_xd-violence]" in output
        for mode in ("fast", "full"):
            for selection in ("ucf-crime", "xd-violence", "both", "none"):
                target = base / f"dry_{mode}_{selection}"
                output = invoke(["--eval-mode", mode, "--dataset", selection,
                                 "--fast-adapter", "/some adapter/training_one",
                                 "--dry-run", "--run-dir", str(target)])
                assert "[01_generate_data]" not in output and "[02_train_fast]" not in output
                for dataset in ("ucf-crime", "xd-violence"):
                    chosen = selection in (dataset, "both")
                    assert (f"[03_fast_eval_{dataset}]" in output) == (mode == "fast" and chosen)
                    assert (f"[06_full_eval_{dataset}]" in output) == (mode == "full" and chosen)
                for stage in ("04_precompute_scores", "05_train_slow"):
                    assert (f"[{stage}]" in output) == (mode == "full")
                assert "[07_hivau_eval]" not in output
                assert not target.exists(), "Dry-run created output files"
        invoke(["--dataset", "invalid"], ok=False)
        invoke(["--dataset"], ok=False)
        invoke(["--eval-mode", "invalid"], ok=False)
        invoke(["--eval-mode"], ok=False)
        for conflicting in (["--eval-mode", "fast", "--full-pipeline"],
                            ["--full-pipeline", "--eval-mode", "fast"]):
            output = invoke(conflicting, ok=False)
            assert "Conflicting evaluation modes" in output

        env = mock_environment(base)
        target = base / "mock_success"
        invoke(["--dataset", "xd-violence", "--full-pipeline", "--run-dir", str(target)], env=env)
        events = [json.loads(line) for line in Path(env["MOCK_EVENTS"]).read_text().splitlines()]
        assert [event["stage"] for event in events] == [
            "data", "train_fast", "precompute", "train_slow", "full_eval"]
        for event in events:
            if event["stage"] in ("fast_eval", "full_eval"):
                assert event["dataset"] == "xd-violence"
                assert event["output"].endswith("/xd-violence")
        selected = events[2]["adapter"]
        assert selected.endswith("/training_mock")
        assert all(event["adapter"] == selected for event in events[2:])
        assert "reactvau_single_frame_" in events[-1]["slow"]
        assert (target / "artifacts.env").is_file()
        # Reuse only the Fast adapter and evaluate the other dataset.
        Path(env["MOCK_EVENTS"]).write_text("")
        invoke(["--fast-adapter", selected, "--eval-mode", "fast", "--dataset", "ucf-crime",
                "--run-dir", str(base / "mock_reuse")], env=env)
        reused = [json.loads(line) for line in Path(env["MOCK_EVENTS"]).read_text().splitlines()]
        assert len(reused) == 1 and reused[0]["stage"] == "fast_eval" and reused[0]["dataset"] == "ucf-crime"
        # Full mode reuses Fast, trains a new Slow, and never calls Fast-only eval.
        Path(env["MOCK_EVENTS"]).write_text("")
        env["MOCK_FAIL_STAGE"] = "fast_eval"
        full_target = base / "mock_reuse_full"
        invoke(["--fast-adapter", selected, "--eval-mode", "full", "--dataset", "both",
                "--run-dir", str(full_target)], env=env)
        full_events = [json.loads(line) for line in Path(env["MOCK_EVENTS"]).read_text().splitlines()]
        assert [event["stage"] for event in full_events] == [
            "precompute", "train_slow", "full_eval", "full_eval"]
        assert all(event["adapter"] == selected for event in full_events)
        assert [event["dataset"] for event in full_events[2:4]] == ["ucf-crime", "xd-violence"]
        new_slow = full_events[-1]["slow"]
        assert new_slow != events[-1]["slow"]
        assert all(event["slow"] == new_slow for event in full_events[2:])
        assert not (full_target / "fast").exists()
        # A Slow training failure must stop full VAD evaluations.
        Path(env["MOCK_EVENTS"]).write_text("")
        env["MOCK_FAIL_STAGE"] = "train_slow"
        invoke(["--fast-adapter", selected, "--eval-mode", "full", "--dataset", "ucf-crime",
                "--run-dir", str(base / "mock_slow_failure")], env=env, ok=False)
        failed = [json.loads(line) for line in Path(env["MOCK_EVENTS"]).read_text().splitlines()]
        assert [event["stage"] for event in failed] == ["precompute", "train_slow"]
        # A training failure must stop all evaluations and downstream training.
        Path(env["MOCK_EVENTS"]).write_text("")
        env["MOCK_FAIL_STAGE"] = "train_fast"
        invoke(["--skip-data", "--dataset", "both", "--full-pipeline", "--run-dir", str(base / "mock_failure")],
               env=env, ok=False)
        failed = [json.loads(line) for line in Path(env["MOCK_EVENTS"]).read_text().splitlines()]
        assert [event["stage"] for event in failed] == ["train_fast"]
    print("PASS: fast/full mode selection, legacy full alias, dataset selection, no-write dry-run, "
          "new Slow handoff, Fast reuse without standalone eval, paths with spaces, failure propagation")


if __name__ == "__main__":
    main()
