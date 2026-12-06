"""Shared input contract for the single-frame fine-tuning ablation.

Keep four-frame sampling groups so query timing, labels, and Slow memory match
the SGF control. Only the last frame is presented to the Fast module.
"""

import json
from pathlib import Path

from PIL import Image

IMAGE_SIZE = 384
IMAGE_TOKENS = 729  # SigLIP patch14: floor(384 / 14) ** 2 = 27 ** 2
TARGET_FPS = 4
QUERY_INTERVAL = 4


def create_single_frame_image(frames, image_size=IMAGE_SIZE):
    """Return the last frame as full-canvas RGB; never repeat or tile it."""
    if image_size != IMAGE_SIZE:
        raise ValueError("The single-frame ablation requires 384x384 inputs")
    if not frames or frames[-1] is None:
        return None
    return frames[-1].convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)


def validate_sampling(target_fps, query_interval):
    """Keep the SGF control's query cadence and Stage-2 score alignment."""
    if (target_fps, query_interval) != (TARGET_FPS, QUERY_INTERVAL):
        raise ValueError(
            "This ablation keeps --target-fps 4 --query-interval 4; "
            "only the Fast input changes to the last frame of each group")


def input_metadata():
    return {
        "input_mode": "single_frame",
        "frame_selection": "last",
        "image_size": IMAGE_SIZE,
        "image_tokens": IMAGE_TOKENS,
        "target_fps": TARGET_FPS,
        "query_interval": QUERY_INTERVAL,
    }


def validate_processor(processor):
    if processor.image_processor.size != {"height": IMAGE_SIZE, "width": IMAGE_SIZE}:
        raise ValueError("Single-frame processor must use 384x384 images")
    if (processor.image_seq_length != IMAGE_TOKENS or
            processor.image_processor.image_seq_length != IMAGE_TOKENS):
        raise ValueError("Single-frame processor must insert 729 image tokens")


def validate_model_and_processor(model, processor):
    """Fail before forward if a 448px backbone was not adapted to SigLIP-384."""
    validate_processor(processor)
    config = model.config
    if config.vision_config.image_size != IMAGE_SIZE:
        raise ValueError("Single-frame vision config must use image_size=384")
    embedding = model.vision_tower.vision_model.embeddings.position_embedding
    if embedding.weight.shape[0] != IMAGE_TOKENS:
        raise ValueError("Single-frame position embedding must have 729 positions")
    if config.text_config.num_image_tokens != IMAGE_TOKENS:
        raise ValueError("Language interface must expect 729 image tokens")
    if config.projection_dim != config.text_config.hidden_size:
        raise ValueError("Visual projection width must match the language hidden size")


def validate_fast_configuration(image_size, weights_path, adapter_path):
    """Require the trained ablation adapter and the matching visual backbone."""
    if image_size != IMAGE_SIZE or not weights_path or not Path(weights_path).is_file():
        raise ValueError("Single-frame inference requires image_size=384 and SigLIP-384 weights")
    if not adapter_path:
        raise ValueError("Provide the fine-tuned single-frame Fast adapter")
    config_path = Path(adapter_path) / "training_config.json"
    if not config_path.is_file():
        raise ValueError(f"Missing single-frame training metadata: {config_path}")
    config = json.loads(config_path.read_text())
    if any(config.get(key) != value for key, value in input_metadata().items()):
        raise ValueError(f"Expected a single-frame fine-tuned adapter: {adapter_path}")


def validate_batch(inputs, image_token_id):
    """Check Fast tensor shapes and image placeholders without changing tensors."""
    pixels = inputs["pixel_values"]
    if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected [B, 3, 384, 384], got {tuple(pixels.shape)}")
    counts = (inputs["input_ids"] == image_token_id).sum(dim=-1)
    if not (counts == IMAGE_TOKENS).all().item():
        raise ValueError(f"Expected 729 image placeholders per sample, got {counts}")


def validate_score_entries(entries, *, adapter_path=None):
    """Reject SGF caches or incompatible single-frame resume files."""
    expected = input_metadata()
    for video, entry in entries.items():
        if any(entry.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Incompatible single-frame score cache: {video}")
        if entry.get("num_queries") != len(entry.get("pg_scores", [])):
            raise ValueError(f"Invalid single-frame score count: {video}")
        if adapter_path is not None and entry.get("adapter_path") != adapter_path:
            raise ValueError(f"Score cache uses a different Fast adapter: {video}")
