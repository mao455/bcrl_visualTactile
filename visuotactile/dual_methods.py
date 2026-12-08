"""Explicit physical semantics for every supported method."""
VISUAL_METHODS = ("visual_history_a", "visual_history_a1", "visual_history_a2", "visual_history_b")
GEOMETRY_METHODS = ("visual_history_a", "visual_history_a1", "visual_history_a2")
STATE_METHODS = ("visual_history_a", "visual_history_a1")
METHODS = ("implicitrdp_fp",) + VISUAL_METHODS
ENCODING_VERSION = "sequential_lane_reference_v1"

def require_known(method):
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    return method

def control_plan(method, prediction):
    require_known(method)
    width = 58 if method == "visual_history_a2" else 29
    if prediction.shape[-1] != width:
        raise ValueError(f"{method} prediction width must be {width}")
    return prediction[..., :29]
