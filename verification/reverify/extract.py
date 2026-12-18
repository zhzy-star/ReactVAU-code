"""Collect last-position Fast attention head outputs for logged Full triggers."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys

import numpy as np

from verification.analysis.records import load_attempt, resolve_input
from .cache import write_cache


class Capture:
    """Hook AV before the language attention output projection mixes heads."""

    def __init__(self, model):
        self.layers = model.language_model.model.layers
        config = model.config.text_config
        self.heads = config.num_attention_heads
        self.dim = config.head_dim
        self.outputs = {}

    def _hook(self, index):
        def save(module, inputs):
            x = inputs[0]
            if x.ndim != 3 or x.shape[-1] != self.heads * self.dim or index in self.outputs:
                raise ValueError(f"unexpected o_proj input or duplicate forward at layer {index}")
            # Clone only the answer-predicting position, never the whole prompt.
            self.outputs[index] = x[:, -1, :].detach().clone()
        return save

    def install(self, stack):
        for i, layer in enumerate(self.layers):
            handle = layer.self_attn.o_proj.register_forward_pre_hook(self._hook(i))
            stack.callback(handle.remove)

    def take(self, size):
        import torch
        count = len(self.layers)
        if len(self.outputs) != count:
            raise ValueError(f"expected {count} attention hooks, got {len(self.outputs)}")
        x = torch.stack([self.outputs[i] for i in range(count)], dim=1)
        self.outputs.clear()
        return x.reshape(size, count * self.heads, self.dim).to(dtype=torch.float16, device="cpu").numpy()


def extract_batches(video, images, batch_size, score, capture, tolerance):
    """Reject misaligned frames, weights or prompts before publishing features."""
    indices = np.flatnonzero(video.triggered)
    result = np.empty((len(indices), len(capture.layers) * capture.heads, capture.dim), np.float16)
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        scores = np.asarray(score([next(images) for _ in ids]))
        if scores.shape != ids.shape or not np.allclose(scores, video.fast[ids], atol=tolerance, rtol=0):
            raise ValueError(f"{video.key}: Fast scores differ at queries {ids.tolist()}. "
                             "Check video frames, adapter, attention backend and prompt.")
        result[start:start + len(ids)] = capture.take(len(ids))
    return result


def frames(cap, video):
    import cv2
    from PIL import Image
    from vad.input_single_frame import create_single_frame_image

    for frame in video.query_frames[video.triggered]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, pixels = cap.read()
        if not ok:
            raise ValueError(f"{video.key}: cannot decode frame {frame}")
        yield create_single_frame_image([Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))])


def run(args):
    directory = resolve_input(args.input)
    summary, videos = load_attempt(directory)
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise ValueError(f"feature directory must be new or empty: {args.output}")
    batch_size = args.batch_size or summary.get("batch_size", 1)
    if summary.get("deterministic"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import torch
        torch.use_deterministic_algorithms(True)
    # The original evaluator imports detect_utils as a sibling script.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval_utils" / "vad"))
    import cv2
    from eval_utils.vad.eval_reactvau_detection_single_frame import PaliGemmaDetector
    from vad.get_prompt_single_frame import get_single_frame_prompt

    prompt = summary.get("paligemma_prompt") or get_single_frame_prompt(add_special_tokens=False)
    config = dict(model_path=args.model or summary["paligemma_model_path"],
                  lora_path=args.lora or summary["paligemma_lora_path"],
                  streamforest_weights_path=args.vision or summary["paligemma_streamforest_weights"],
                  attn_implementation=args.attn or summary.get("paligemma_attn", "sdpa"),
                  vision_feature_layer=summary.get("paligemma_vision_feature_layer", -2))
    detector = PaliGemmaDetector(device=args.device, **config)
    capture = Capture(detector.model)
    layout = dict(layers=len(capture.layers), heads_per_layer=capture.heads, head_dim=capture.dim,
                  model=config, prompt=prompt, position="last_pre_o_proj")

    def extract_video(video):
        path = args.videos / (video.video_name + ".mp4")
        print(f"{path.name}: {video.triggered.sum()} triggers", flush=True)
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f"cannot open {path}")
            return extract_batches(video, frames(cap, video), batch_size,
                                   lambda batch: detector.batch_score_frames(batch, prompt),
                                   capture, args.score_atol)
        finally:
            cap.release()

    with ExitStack() as stack:
        capture.install(stack)
        write_cache(args.output, directory, videos, layout, extract_video,
                    extraction=dict(batch_size=batch_size, score_atol=args.score_atol,
                                    deterministic=bool(summary.get("deterministic"))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Full evaluation log directory")
    parser.add_argument("--videos", type=Path, required=True, help="directory containing the .mp4 files")
    parser.add_argument("--output", type=Path, required=True, help="new or empty feature directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, help="default to the logged Fast batch size")
    parser.add_argument("--score-atol", type=float, default=.01, help="maximum absolute Fast score error")
    parser.add_argument("--attn", choices=("sdpa", "eager", "flash_attention_2"))
    parser.add_argument("--model", help="override PaliGemma path")
    parser.add_argument("--lora", help="override single-frame LoRA directory")
    parser.add_argument("--vision", help="override 384px vision weights file")
    args = parser.parse_args(argv)
    if (args.batch_size is not None and args.batch_size < 1) or not 0 <= args.score_atol < 1:
        parser.error("batch size must be positive and score-atol in [0, 1)")
    try:
        run(args)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
