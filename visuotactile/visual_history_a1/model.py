"""A1 reached-state planner; control is exclusively the independent feedback branch."""
from ..visual_history_a.model import VisualHistoryPolicy as ReachedPolicy

VERSION = 'visual_history_a1_dino_rgbd_lags12_6_0_q87_h12_k3_independent_v1'

class VisualHistoryPolicy(ReachedPolicy):
    """The qualified A0 geometry frontend is reusable without changing tensors."""
    pass
