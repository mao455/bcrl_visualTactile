"""Wall-clock pacing only: never changes sampling, gradients, or optimizer state."""
import json
import math
from collections import deque
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / 'configs/formal_runtime.json'


class PacingController:
    def __init__(self, policy=DEFAULT):
        self.policy = Path(policy)
        self.samples = deque(maxlen=30)
        self.idle = 0.

    def observe(self, value):
        if isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 100:
            self.samples.append(float(value))

    def update(self, now):
        policy = json.loads(self.policy.read_text())
        if policy.get('version') != 'tight_runtime_pacing_v1':
            raise ValueError('Unknown runtime pacing policy')
        low, high = policy['target_utilization']
        if not 0 < low <= high <= 100:
            raise ValueError('Invalid GPU target')
        mean = sum(self.samples) / len(self.samples) if self.samples else None
        if len(self.samples) >= 20 and not low <= mean <= high:
            # Convert the measured duty cycle to a requested sleep/work ratio.
            # Bound each correction to avoid noisy bang-bang throttling.
            desired = max(0., min(2., (1 + self.idle) * mean / ((low + high) / 2) - 1))
            self.idle += max(-.2, min(.2, desired - self.idle))
        return dict(idle_ratio=self.idle, target_utilization=[low, high], utc=now,
                    mean_utilization=mean, samples=len(self.samples),
                    scope='whole-device 1Hz rolling samples; pacing only')
