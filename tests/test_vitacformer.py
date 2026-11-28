"""Causality, independent supervision clocks, absolute blocks and schedule."""
import math
import numpy as np
import torch
from visuotactile.vitac_data import causal_window, targets
from visuotactile.vitac_controller import aggregate_absolute
from visuotactile.vitac_training import learning_rate_factor


def record(n=125):
    t=np.arange(n,dtype=np.float64)/60
    return dict(time=t,q=np.ones((n,29),np.float32)*.3,u=np.ones((n,29),np.float32)*.7,
                legal=np.ones(n,bool),segment=np.zeros(n,np.int64),
                force_time=np.arange(n*2,dtype=np.float64)/120-1/120,
                force=np.arange(n*2*15,dtype=np.float32).reshape(-1,15),force_valid=np.ones(n*2,bool))


def test_observation_window_never_uses_future():
    r=record();a=70
    x=causal_window(r['time'],r['q'],r['force_time'],r['force'],r['force_valid'],r['time'][a])
    altered=record();altered['q'][a+1:]=999;altered['force'][2*a+2:]=999
    y=causal_window(altered['time'],altered['q'],altered['force_time'],altered['force'],altered['force_valid'],r['time'][a])
    np.testing.assert_array_equal(x['qpos'],y['qpos']);np.testing.assert_array_equal(x['tactile'],y['tactile'])
    assert x['qpos'].shape==(6,29) and x['tactile'].shape==(18,30)
    np.testing.assert_array_equal(x['tactile'][:,15:],x['tactile'][:,:15]-x['tactile'][:1,:15])


def test_force_and_action_masks_use_their_own_clocks():
    r=record();x=targets(r,100)
    assert x['action_valid'].sum()==25
    assert x['future_valid'].sum()==13
    np.testing.assert_allclose(x['actions'][0]+r['q'][100],r['u'][100])
    r['legal'][110:]=False;r['segment'][110:]=-1
    y=targets(r,100)
    assert y['action_valid'].sum()==10 and y['future_valid'].sum()==5
    assert not y['actions'][~y['action_valid']].any()


def test_aggregation_converts_each_planning_reference_before_weighting():
    q0=np.ones(29)*10;q1=np.ones(29)*20
    b0=np.ones((100,29))+.0+q0;b1=np.ones((100,29))*2+q1
    got=aggregate_absolute([(0,b0),(6,b1)],6)
    w=np.exp(-.01*np.arange(2))[::-1];w/=w.sum()
    np.testing.assert_allclose(got,11*w[0]+22*w[1],rtol=1e-6)
    assert np.all(aggregate_absolute([(0,b0),(6,b1)],100)==22)


def test_public_schedule_boundaries():
    assert learning_rate_factor(0,28560)==0
    assert learning_rate_factor(500,28560)==.5
    assert learning_rate_factor(1000,28560)==1
    assert abs(learning_rate_factor(14780,28560)-.5)<1e-14
    assert learning_rate_factor(28560,28560)==0
