"""Single-frame Fast prompt; keep the existing Slow verification prompt."""

try:
    from .get_prompt import get_sf_prompt
except ImportError:  # Direct execution of vad/training entry points.
    from get_prompt import get_sf_prompt

SINGLE_FRAME_PROMPT = (
    "Analyze the video frame. Is there any anomalous behavior, "
    "safety hazard, or event that disrupts the normal scene? Answer:"
)


def get_single_frame_prompt(add_special_tokens=False):
    return ("<image>" if add_special_tokens else "") + SINGLE_FRAME_PROMPT
