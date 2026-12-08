"""Read-only one-tick A/B label diagnostic. No training, policies or simulator.

Run from project root: python -m tools.tight_ab_oracle_check --split validation
Use --published-only if the private numeric observations are unavailable.
"""
import argparse
import json

import torch

from visuotactile.dual_data import CURRENT, Pool, path, sha256
from visuotactile.position_control import (
    REACHABLE_POSITION_EXECUTION as ADAPTER,
    project_processed_position_targets as project,
    reachable_position_bounds,
)

GROUPS = {"arm": slice(0, 7), "hand": slice(7, 29)}


def published():
    """Recover RMS of previous target minus measured q, including student prefixes."""
    manifest = json.loads(path(CURRENT).read_text())
    n = sum(len(manifest["entries"][i]["supervision_mask"]) for i in manifest["splits"]["train"])
    a, b = [json.loads(path("data/current/visual_history_" + m + "_statistics.json").read_text())
            for m in "ab"]
    if not (a["manifest_sha256"] == b["manifest_sha256"] == sha256(CURRENT)):
        raise ValueError("Base statistics/manifest mismatch")
    a, b = a["statistics"], b["statistics"]
    if any(a[k] != b[k] for k in ("robot_mean", "robot_std")):
        raise ValueError("Robot statistics differ between A and B")
    mean = torch.tensor(a["robot_mean"][87:116], dtype=torch.double)
    std = torch.tensor(a["robot_std"][87:116], dtype=torch.double)
    if n < 2 or (std <= 1.00001e-5).any():
        raise ValueError("Cannot reconstruct RMS from clamped statistics")
    second = mean.square() + std.square() * ((n - 1) / n)
    return dict(all_training_ticks=n,
                command_stats_agree=all(a["command_" + k] == b["action_" + k]
                                        for k in ("scale", "offset")),
                previous_target_minus_measured_rms_rad={
                    k: float(second[s].mean().sqrt()) for k, s in GROUPS.items()})


def probe(records):
    """Use the SAME recorded previous target on every row. No recursive rollout."""
    rows = []
    for record in records:
        mask = record["supervision_mask"].bool()
        if not mask.any():
            continue
        prev = record["robot"][mask, 58:87].float()
        u = record["u_expert"][mask].float()
        q = record["q_reached"][mask].float()
        limits = record["joint_limits"].float()
        bounds = reachable_position_bounds(prev, limits, ADAPTER)
        span = bounds[..., 1] - bounds[..., 0]
        a = project(q, prev, limits, ADAPTER)
        b = project(u, prev, limits, ADAPTER)
        rows.append(torch.stack((prev, u, q, span, a, b), dim=0))
    if not rows:
        raise ValueError("No supervised source ticks")
    prev, u, q, span, a, b = torch.cat(rows, dim=1).unbind()
    tol = ADAPTER["roundoff_tolerance_rad"]
    report = dict(supervised_ticks=len(u), tolerance_rad=tol,
                  scope="one-step label substitution at recorded previous targets; no learned policy")
    for name, s in GROUPS.items():
        da, du = (a - prev)[:, s], (u - prev)[:, s]
        moving = (du.abs() > tol) & (da.abs() > tol)
        error = (a - u).abs()[:, s]
        width = span[:, s]
        free = width > tol
        report[name] = dict(
            joint_ticks=error.numel(),
            A_projected_q_vs_u_mae_rad=error.mean().item(),
            A_projected_q_vs_u_p95_abs_rad=torch.quantile(error, .95).item(),
            A_projection_changed_joint_ticks=int(((a - q)[:, s].abs() > tol).sum()),
            B_projected_u_vs_u_max_abs_rad=(b - u)[:, s].abs().max().item(),
            both_moving_joint_ticks=int(moving.sum()),
            opposite_direction_joint_ticks=int((moving & ((da * du) < 0)).sum()),
            mean_abs_required_residual_in_spans=float((error[free] / width[free]).mean()) if free.any() else None,
            excluded_degenerate_spans=int((~free).sum()))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published-only", action="store_true")
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    args = parser.parse_args()
    if args.published_only:
        result = published()
    else:
        pool = Pool(CURRENT)
        result = probe(pool.records[i] for i in pool.ids(args.split))
        result.update(split=args.split, manifest_sha256=sha256(CURRENT))
    print(json.dumps(result, indent=2, allow_nan=False))
