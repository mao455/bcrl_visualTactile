"""Different clocks must preserve native block alignment and causal resets."""
import numpy as np
from visuotactile.vitac_execution import BlockExecution


def test_real_history_cold_start_and_filled_author_parity():
    rng=np.random.default_rng(41)
    author=BlockExecution();real=BlockExecution(dict(mode='real_history'))
    for tick in range(0,145,6):
        block=rng.normal(size=(100,29)).astype(np.float32)
        a=author.query(tick,block);b=real.query(tick,block)
        if tick==0:np.testing.assert_array_equal(b,block[:6])
        if tick>=96:np.testing.assert_allclose(a,b,atol=1e-6,rtol=0)
        if tick==96:assert len(real.blocks)==17


def test_constant_and_global_ramp_slots():
    for mode in ('author','real_history','latest'):
        execution=BlockExecution(dict(mode=mode))
        for tick in range(0,109,6):
            block=np.full((100,29),.7,np.float32)
            execution.query(tick,block)
            for offset in range(6):np.testing.assert_allclose(execution.action(tick+offset),.7,atol=1e-7)
    for hz in (10,60):
        execution=BlockExecution(dict(mode='latest',planning_hz=hz))
        for tick in range(0,18,execution.stride):
            execution.query(tick,np.repeat((tick+np.arange(100))[:,None]*.001,29,axis=1))
            for offset in range(execution.stride):np.testing.assert_allclose(execution.action(tick+offset),(tick+offset)*.001,atol=1e-8)


def test_latest_first_input_identical_and_lane_history_isolated():
    a=BlockExecution(dict(mode='latest',planning_hz=10));b=BlockExecution(dict(mode='latest',planning_hz=60))
    block=np.arange(2900,dtype=np.float32).reshape(100,29)/1000
    np.testing.assert_array_equal(a.query(0,block)[0],b.query(0,block)[0])
    b.query(1,block+1)
    np.testing.assert_array_equal(a.action(1),block[1])
    fresh=BlockExecution(dict(mode='real_history'))
    np.testing.assert_array_equal(fresh.query(0,block)[0],block[0])
