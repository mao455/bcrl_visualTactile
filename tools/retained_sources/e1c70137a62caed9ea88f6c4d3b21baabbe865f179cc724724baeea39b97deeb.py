"""Inactive, pure fixture checks for a possible future evaluation continuation.

This module cannot inspect a process, read a cohort, spawn a worker, dispatch a
wave or activate an owner. Inputs are already-frozen lifecycle inventories.
It deliberately supplies no startup timeout: legitimate initialization was
observed to take 885.50 seconds. Runtime integration needs separate review.
"""
from __future__ import annotations

import math
from typing import Any

DEADLINE = 1795684571.2261844
SAMPLER_SEED = 7091
ROLES = ("A_new", "B_new", "A_parent", "B_parent")
POPULATIONS = {"development": (8, 28911000), "test": (64, 28912000)}


class Rejected(ValueError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Rejected(message)


def require_closed_identities(expected: list[dict], observed: list[dict]) -> None:
    """Require explicit exact identity and reaping proof for every owned actor.

    This does not query processes or establish that the supplied proof is true.
    A future census creator must independently verify it before inventorying.
    """
    identity = ("name", "pid", "create_time", "cwd", "argv")
    _require(bool(expected), "Missing original owned-process identity census")
    _require(len(expected) == len(observed), "Incomplete closure population")
    names = [row.get("name") for row in expected]
    _require(None not in names and len(set(names)) == len(names), "Duplicate identity")
    actual = {row.get("name"): row for row in observed}
    _require(len(actual) == len(observed) and set(actual) == set(names), "Closure names differ")
    for frozen in expected:
        proof = actual[frozen["name"]]
        _require(all(key in frozen and proof.get(key) == frozen[key] for key in identity),
                 "Original identity changed")
        _require(proof.get("alive") is False and proof.get("reaped") is True,
                 "Original actor is not proven reaped")
        _require(proof.get("gpu_resident") is False, "Original GPU residue unresolved")


def classify_frozen_inventory(cohort: str, waves: list[dict[str, Any]], *,
                              expected_actors: list[dict], closure: list[dict]) -> dict:
    """Classify lifecycle only; success, loss and trajectory payloads forbidden.

    `runtime_paths` is an inventory of known, regular, non-symlink artifacts;
    actual path validation and source/plan/owner hashes remain unimplemented.
    Every artifact or stage-launch indication consumes the whole four-lane wave.
    Unknown artifacts and non-prefix launch evidence reject the entire census.
    """
    require_closed_identities(expected_actors, closure)
    _require(cohort in POPULATIONS, "Unknown cohort")
    count, first_seed = POPULATIONS[cohort]
    _require(len(waves) == count, "Original cohort population changed")
    rows = []
    unlaunched_seen = False
    allowed_keys = {"index", "seed", "roles", "deadline", "sampler_seed", "cpus",
                    "rates", "microbatch", "stage_log", "status_referenced",
                    "runtime_paths", "unknown_paths", "symlinks", "terminal_receipts"}
    for index, wave in enumerate(waves):
        _require(set(wave) == allowed_keys, "Inventory fields differ or contain outcomes")
        _require(type(wave["index"]) is int and wave["index"] == index,
                 "Wave order changed")
        _require(type(wave["seed"]) is int and wave["seed"] == first_seed + index,
                 "Frozen initial-state population changed")
        rotation = index % len(ROLES)
        _require(tuple(wave["roles"]) == ROLES[rotation:] + ROLES[:rotation],
                 "Cyclic role positions changed")
        _require(type(wave["deadline"]) in (int, float) and
                 math.isfinite(wave["deadline"]) and wave["deadline"] == DEADLINE,
                 "Original finite deadline changed")
        _require(type(wave["sampler_seed"]) is int and wave["sampler_seed"] == SAMPLER_SEED,
                 "Inference noise changed")
        _require(wave["cpus"] == "8-23" and wave["rates"] == [120, 60, 5] and
                 type(wave["microbatch"]) is int and wave["microbatch"] == 2,
                 "Execution settings changed")
        _require(not wave["unknown_paths"] and not wave["symlinks"],
                 "Unknown artifact or symlink blocks census")
        _require(type(wave["stage_log"]) is bool and type(wave["status_referenced"]) is bool,
                 "Ambiguous stage evidence")
        _require(isinstance(wave["runtime_paths"], list) and
                 all(isinstance(path, str) and path and not path.startswith("/") and
                     ".." not in path.split("/") for path in wave["runtime_paths"]),
                 "Runtime artifact inventory invalid")
        _require(type(wave["terminal_receipts"]) is bool, "Ambiguous terminal evidence")
        consumed = bool(wave["stage_log"] or wave["status_referenced"] or wave["runtime_paths"])
        _require(not wave["terminal_receipts"] or consumed, "Terminal evidence lacks launch history")
        _require(not (consumed and unlaunched_seen), "Out-of-order launch history")
        if not consumed:
            unlaunched_seen = True
            state = "provably_never_launched_wave"
        else:
            state = "terminal_receipts_present" if wave["terminal_receipts"] else "consumed_or_ambiguous_wave"
        rows.append({"index": index, "registered_lanes": 4, "state": state})
    eligible = [row["index"] for row in rows if row["state"] == "provably_never_launched_wave"]
    return {"inactive_fixture_only": True, "cohort": cohort, "registered_waves": count,
            "registered_lanes": count * 4, "eligible_indices": eligible, "waves": rows,
            "physical_execution_count": None, "software_complete_count": None,
            "outcome_or_protocol_validation_performed": False}


def fixture_capacity_decision(row: dict, *, now: float) -> bool:
    """Pure launch-capacity fixture; external GPU presence is never a veto.

    Reserve original 4GiB VRAM /10GiB RAM plus estimated evaluation residents
    11264MiB /16GiB. This is an admission estimate, not a runtime guarantee.
    """
    for key in ("utc", "query_started_utc", "gpu_free_mib", "ram_available_bytes", "disk_free_bytes"):
        value = row.get(key)
        _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                 "Invalid capacity measurement")
    _require(-2 <= now - row["utc"] < 3 and
             0 <= row["utc"] - row["query_started_utc"] < 12, "Stale capacity")
    return (row["gpu_free_mib"] >= 4096 + 11264 and
            row["ram_available_bytes"] >= (10 + 16) * 2**30 and
            row["disk_free_bytes"] >= 12 * 2**30)
