"""CPU-only synthetic lifecycle tests; never read actual science or processes."""
import copy
import unittest

from outputs.diagnostics.tight_paired_dagger_20261122_01 import evaluation_contingency11 as c


def fixture(cohort="development"):
    count, seed = c.POPULATIONS[cohort]
    rows = []
    for index in range(count):
        rot = index % 4
        rows.append(dict(index=index, seed=seed + index,
                         roles=list(c.ROLES[rot:] + c.ROLES[:rot]),
                         deadline=c.DEADLINE, sampler_seed=7091, cpus="8-23",
                         rates=[120, 60, 5], microbatch=2, stage_log=False,
                         status_referenced=False, runtime_paths=[], unknown_paths=[],
                         symlinks=[], terminal_receipts=False))
    actors = [dict(name=name, pid=100 + index, create_time=10., cwd="/fixture/project",
                   argv=["python", "-m", name])
              for index, name in enumerate(("owner", "driver", "helper", "monitor", "worker"))]
    closure = [dict(actor, alive=False, reaped=True, gpu_resident=False) for actor in actors]
    return rows, actors, closure


class LifecycleTests(unittest.TestCase):
    def classify(self, rows, actors, closed, cohort="development"):
        return c.classify_frozen_inventory(cohort, rows, expected_actors=actors, closure=closed)

    def test_completed_consumed_and_unlaunched_suffix(self):
        rows, actors, closed = fixture()
        rows[0].update(stage_log=True, terminal_receipts=True)
        rows[1].update(stage_log=True)
        result = self.classify(rows, actors, closed)
        self.assertEqual(result["eligible_indices"], list(range(2, 8)))
        self.assertEqual(result["registered_lanes"], 32)
        self.assertIsNone(result["software_complete_count"])
        self.assertFalse(result["outcome_or_protocol_validation_performed"])

    def test_every_runtime_artifact_consumes_whole_wave(self):
        for artifact in ("run_started.json", "eval_startup.json", "lane00/started.json",
                         "lane00/initial_collision.json", "lane00/result.json",
                         "lane00/numeric.h5", "startup_tracebacks.log"):
            with self.subTest(artifact=artifact):
                rows, actors, closed = fixture()
                rows[0]["runtime_paths"] = [artifact]
                self.assertEqual(self.classify(rows, actors, closed)["eligible_indices"], list(range(1, 8)))

    def test_status_without_log_also_consumes(self):
        rows, actors, closed = fixture()
        rows[0]["status_referenced"] = True
        self.assertNotIn(0, self.classify(rows, actors, closed)["eligible_indices"])

    def test_full_test_population_preserved_when_all_missing(self):
        rows, actors, closed = fixture("test")
        result = self.classify(rows, actors, closed, "test")
        self.assertEqual(result["registered_lanes"], 256)
        self.assertEqual(len(result["eligible_indices"]), 64)
        self.assertIsNone(result["physical_execution_count"])

    def test_unknown_paths_symlinks_and_outcomes_rejected(self):
        for key, value in (("unknown_paths", ["mystery"]), ("symlinks", ["lane00"]),
                           ("success", True), ("runtime_paths", ["../escape"])):
            with self.subTest(key=key):
                rows, actors, closed = fixture()
                rows[0][key] = value
                with self.assertRaises(c.Rejected): self.classify(rows, actors, closed)

    def test_out_of_order_launch_rejected(self):
        rows, actors, closed = fixture()
        rows[1]["stage_log"] = True
        with self.assertRaises(c.Rejected): self.classify(rows, actors, closed)

    def test_changed_scientific_settings_rejected(self):
        for key, value in (("index", 1), ("seed", 28911001), ("roles", list(reversed(c.ROLES))),
                           ("deadline", c.DEADLINE + 1), ("sampler_seed", 7101),
                           ("cpus", "0-23"), ("rates", [120, 60, 10]), ("microbatch", 4)):
            with self.subTest(key=key):
                rows, actors, closed = fixture()
                rows[0][key] = value
                with self.assertRaises(c.Rejected): self.classify(rows, actors, closed)

    def test_live_or_unreaped_or_mismatched_actor_rejected(self):
        for key, value in (("alive", True), ("reaped", False), ("gpu_resident", True),
                           ("pid", 999), ("create_time", 11.), ("argv", ["other"]),
                           ("cwd", "/other")):
            with self.subTest(key=key):
                rows, actors, closed = fixture()
                closed[0][key] = value
                with self.assertRaises(c.Rejected): self.classify(rows, actors, closed)

    def test_missing_closure_or_population_rejected(self):
        rows, actors, closed = fixture()
        with self.assertRaises(c.Rejected): self.classify(rows[:-1], actors, closed)
        with self.assertRaises(c.Rejected): self.classify(rows, actors, closed[:-1])
        with self.assertRaises(c.Rejected): self.classify(rows, [], [])

    def test_terminal_receipts_alone_do_not_certify_launch_or_success(self):
        rows, actors, closed = fixture()
        rows[0]["terminal_receipts"] = True
        with self.assertRaises(c.Rejected): self.classify(rows, actors, closed)


class CapacityTests(unittest.TestCase):
    def row(self):
        return dict(utc=100., query_started_utc=99., gpu_free_mib=15360,
                    ram_available_bytes=26 * 2**30, disk_free_bytes=12 * 2**30,
                    external_gpu_processes=[123], gpu_util_percent=100)

    def test_external_presence_and_utilization_do_not_veto_capacity(self):
        self.assertTrue(c.fixture_capacity_decision(self.row(), now=100.))

    def test_each_insufficient_resource_blocks(self):
        for key in ("gpu_free_mib", "ram_available_bytes", "disk_free_bytes"):
            row = self.row()
            row[key] -= 1
            self.assertFalse(c.fixture_capacity_decision(row, now=100.))

    def test_stale_invalid_and_bool_telemetry_rejected(self):
        with self.assertRaises(c.Rejected): c.fixture_capacity_decision(self.row(), now=103.)
        for value in (float("nan"), True, -1, None):
            row = self.row()
            row["gpu_free_mib"] = value
            with self.assertRaises(c.Rejected): c.fixture_capacity_decision(row, now=100.)

    def test_fixture_inputs_not_mutated(self):
        rows, actors, closed = fixture()
        original = copy.deepcopy((rows, actors, closed))
        c.classify_frozen_inventory("development", rows, expected_actors=actors, closure=closed)
        self.assertEqual((rows, actors, closed), original)


if __name__ == "__main__": unittest.main()
