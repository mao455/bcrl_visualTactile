import copy
import unittest
from types import SimpleNamespace

import torch

from visuotactile.inference_planning import planning_profile, validate_planning_stride
from visuotactile.native_controller import NativeController, InferenceTimings


class InferencePlanningTests(unittest.TestCase):
    def test_cadence_does_not_mutate_training_contract(self):
        contract = dict(horizon=24, commit=12, native_hz=60, physics_hz=120, inference_steps=16)
        original = copy.deepcopy(contract)
        for k, hz in ((12, 5), (6, 10), (3, 20)):
            p = planning_profile(contract, k)
            self.assertEqual(p['plan_hz'], hz)
            self.assertEqual(p['training_cache_stride'], 12)
            self.assertEqual(p['horizon'], 24)
        self.assertEqual(contract, original)

    def test_invalid_or_unmatched_cadence_rejected(self):
        for k in (True, 0, 1, 4, 24, 6.0, '6'):
            with self.assertRaises(ValueError):
                validate_planning_stride(k)
        for contract in (None, {}, dict(horizon=12, commit=12, native_hz=60, physics_hz=120)):
            with self.assertRaises(ValueError):
                validate_planning_stride(6, contract)

    def test_actual_plan_selection_and_counts(self):
        for k in (12, 6, 3):
            controller = object.__new__(NativeController)
            controller.planning_stride = k
            controller.plan_count = 0
            controller.position_mode = False
            controller.first_plan_recorder = None
            controller.next_step = 0
            controller.timings = InferenceTimings('cpu')
            observed = []
            for tick in range(29):
                plan = torch.arange(24)[None, :, None].expand(1, 24, 29).float()/100
                plan = plan + (tick//k)/10 if tick % k == 0 else None
                packet = dict(episode_id=torch.tensor([0]))
                controller._pending_observation = (packet, tick, controller.timings.begin('test', tick))
                command = controller.finish_plan(plan)
                observed.append(float(command[0, 0]))
                self.assertAlmostEqual(observed[-1], (tick//k)/10+(tick % k)/100, places=6)
            self.assertEqual(controller.plan_count, (29+k-1)//k)
            self.assertEqual(controller.next_step, 29)

    def test_missing_or_extra_plan_rejected(self):
        controller = object.__new__(NativeController)
        controller.planning_stride = 3
        controller._pending_observation = ({}, 0, None)
        with self.assertRaises(ValueError):
            controller.finish_plan(None)
        controller._pending_observation = ({}, 1, None)
        with self.assertRaises(ValueError):
            controller.finish_plan(torch.zeros(1, 24, 29))


if __name__ == '__main__':
    unittest.main()
