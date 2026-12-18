"""Bind ordered, pre-projection Fast head outputs to a particular Full attempt."""

import hashlib
import json

import numpy as np


def fingerprints(directory):
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("summary.json", "video_results.json")}


def _filename(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest() + ".npy"


def _shape(video, layout):
    return (int(video.triggered.sum()), layout["layers"] * layout["heads_per_layer"],
            layout["head_dim"])


def _check(x, shape):
    if x.shape != shape or x.dtype != np.float16 or not np.isfinite(x).all():
        raise ValueError(f"expected finite float16 Fast head features of shape {shape}")


def write_cache(output, directory, videos, layout, extract_video, *, extraction=None):
    """Publish the manifest only after all videos have been written successfully."""
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"feature directory must be empty: {output}")
    manifest = dict(version=1, inputs=fingerprints(directory), layout=layout, extraction=extraction)
    for v in videos:
        shape = _shape(v, layout)
        if shape[0]:
            features = extract_video(v)
            _check(features, shape)
            np.save(output / _filename(v.key), features, allow_pickle=False)
            del features
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


class Features:
    """Open one video at a time. Array rows follow ascending Full trigger order."""

    def __init__(self, path, directory, videos):
        meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if meta["version"] != 1 or meta["inputs"] != fingerprints(directory):
            raise ValueError("feature cache does not match these Full logs")
        self.path = path
        self.layout = meta["layout"]
        self.shapes = {v.key: _shape(v, self.layout) for v in videos}

    def __getitem__(self, key):
        shape = self.shapes[key]
        if not shape[0]:
            return np.empty(shape, dtype=np.float16)
        x = np.load(self.path / _filename(key), mmap_mode="r", allow_pickle=False)
        _check(x, shape)
        return x
