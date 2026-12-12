"""Experiment definitions, shared by training, evaluation and manifests."""

VARIANTS = {
    "full": {"pemf": True, "sftw": True, "pool": True, "current": True},
    "wo_pemf": {"pemf": False, "sftw": True, "pool": True, "current": True},
    "wo_sftw": {"pemf": True, "sftw": False, "pool": True, "current": True},
    "wo_pool": {"pemf": True, "sftw": True, "pool": False, "current": True},
    "wo_current": {"pemf": True, "sftw": True, "pool": True, "current": False},
}


def specification(variant):
    return {
        "variant": variant,
        "branches": dict(VARIANTS[variant]),
        "fast_input": "single_frame",
        "aps_enabled": True,
        "history_updates": "unchanged",
        "pool_text_enabled": VARIANTS[variant]["pool"],
        "training_current": "now" if VARIANTS[variant]["current"] else "none",
        "eval_current": "rt_anomaly" if VARIANTS[variant]["current"] else "none",
        "empty_visual_policy": "zero_tokens_no_fallback",
    }
