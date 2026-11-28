# Fixed public ViTacFormer adaptation

Upstream: <https://github.com/RoboVerseOrg/ViTacFormer/tree/d94788272b5f5e18a80bf62e3e5d51e7d2581d77>.
RSS paper: <https://www.roboticsproceedings.org/rss22/p129.html>.
The upstream files and Apache-2.0/DETR notices are retained. `UPSTREAM.json`
contains original-file identities; `tight_adapter.patch` describes model changes.
The repository's Python namespace imports this vendor directly, without editable
installation of another `detr` package or another simulator.

The ACT/CVAE, shared pretrained ResNet-18, bidirectional visual/tactile attention,
18-slot future-force head and future-force-conditioned 100-slot action decoder
are the fixed author's implementation. Dimensions are configurable: three actual
RGB views, 6x29 joint history, 18x30 tactile history and 100x29 joint commands.
The 30 tactile channels are five local three-axis forces plus their differences
from the window's first frame. No missing hand, torque or fourth image is faked.
The posterior, output heads and normalization all use the same actual dimensions.

Teacher forcing receives measured future force only for independently valid
expert-contiguous physical-time slots. Invalid teacher slots receive the model's
prediction. Validation/deployment use predicted tactile and deployment's z=0
prior; action labels and future-force labels never enter deployment. Loss is the
public padded-mean action L1 + 10 KL + independently masked tactile L1. The paper's
additional end-effector pose loss is absent from public ACTPolicy and this run.

Unused MultiheadAttention weight returns are disabled (`need_weights=False`).
PyTorch may select a different attention kernel: this preserves the architecture
and mathematical objective, without a claim of bitwise reproduction of upstream.
The public ResNet18 IMAGENET1K_V1 initializer is the only borrowed model weight.
All task data, remaining weights and joint dimensions come from this project.

`visuotactile/vitac_data.py` owns shared live/offline physical-time preprocessing.
`vitac_model.py` supplies dimensions/loss; `vitac_training.py` owns finite full-
anchor traversals and full-state recovery. `vitac_controller.py` is the policy
interface inside the existing native queue executor. The executor's physics,
reset, strict success, target projection and command feedback are retained.
