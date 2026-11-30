"""Execution clocks and selection of absolute author-model prediction blocks."""
from pathlib import Path
import json
import numpy as np
import torch
from third_party.vitacformer.aggregation import make_aggregator


DEFAULT = dict(version='vitac_execution_v1', mode='author', planning_hz=10,
               control_hz=60, physics_hz=120, horizon=100)


def execution_config(value=None):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    cfg = DEFAULT | (value or {})
    if cfg['mode'] not in ('author', 'real_history', 'latest'):
        raise ValueError('Unknown ViTacFormer execution mode')
    if (cfg['control_hz'], cfg['physics_hz'], cfg['horizon']) != (60, 120, 100):
        raise ValueError('Native physical/control clocks and action horizon are fixed')
    if cfg['planning_hz'] not in (10, 60) or (cfg['planning_hz'] == 60 and cfg['mode'] != 'latest'):
        raise ValueError('Only the latest-block candidate queries at60Hz')
    cfg['planning_stride'] = cfg['control_hz'] // cfg['planning_hz']
    return cfg


class BlockExecution:
    """Each lane owns its history. Blocks must already be absolute radians."""
    def __init__(self, configuration=None):
        self.config = execution_config(configuration)
        self.stride = self.config['planning_stride']
        self.author = make_aggregator(stride=self.stride)
        self.blocks = []
        self.output = None
        self.query_tick = None

    def query(self, tick, absolute):
        block = np.asarray(absolute, dtype=np.float32)
        if block.shape != (100, 29) or not np.isfinite(block).all():
            raise ValueError('A finite100x29 absolute-radian block is required')
        if tick % self.stride or (self.query_tick is not None and tick != self.query_tick + self.stride):
            raise ValueError('Lost, repeated or incorrectly clocked V query')
        self.blocks = [(t, b) for t, b in self.blocks if tick-t < 100]
        self.blocks.append((tick, block.copy()))
        self.query_tick = tick
        mode = self.config['mode']
        if mode == 'author':
            self.output = np.asarray(self.author.action_aggregate({'action': torch.from_numpy(block)[None]})['action'], np.float32)
        elif mode == 'latest':
            self.output = block[:self.stride].copy()
        else:
            rows = []
            for offset in range(self.stride):
                eligible = [(tick+offset-t, b) for t, b in self.blocks if 0 <= tick+offset-t < 100]
                # Author weights favor newer real blocks, with the same0.01 exponent.
                weights = np.exp(-.01*np.arange(len(eligible)-1, -1, -1))
                weights /= weights.sum()
                rows.append(sum(w*b[k].astype(np.float64) for w, (k, b) in zip(weights, eligible)))
            self.output = np.asarray(rows, np.float32)
        return self.output

    def action(self, tick):
        offset = tick-self.query_tick if self.query_tick is not None else -1
        if not 0 <= offset < self.stride:
            raise ValueError('No current arrived V prediction covers this control tick')
        return self.output[offset].copy()
