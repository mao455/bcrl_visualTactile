"""Read-only numeric verification of the completed sensor-to-expert experiment."""
import json,time
from pathlib import Path
import h5py,numpy as np
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.compact import sha256
from tools.sensor_expert_report import ROOT,PUBLIC,read


def verify():
    rows=[]
    for p in sorted(ROOT.glob('*/estimate_*/estimates.json')):
        records=read(p);bridge=ActorBridge(read(p.parent/'sensor_calibration.json'));errors=[];goal_errors=[]
        with h5py.File(p.parent/'numeric.h5') as f:
            obs=f['episode/obs'];prop=obs['proprio'][:];target=obs['actuator_target_rad'][:]
            tr=f['episode/transition'];actual=tr['expert_actor_input_diagnostic'][:];cmd=tr['submitted_action'][:]
            for tick,r in enumerate(records):
                bridge.advance(r['object_est'],r['hole_est'],tick)
                assert bridge.stage==r['stage'] and bridge.near_count==r['near_count']
                goal=bridge.goal(r['hole_est'])
                if 'goal_est' in r:goal_errors.append(float(np.abs(goal-r['goal_est']).max()))
                errors.append(float(np.abs(bridge.build(prop[tick],target[tick],r['object_est'],goal)-r['actor']).max()))
            actor_error=(None if p.parent.parent.name=='estimate01' else float(np.abs(actual[:,:140]-np.array([r['actor'] for r in records])).max()))
            command_error=float(np.abs(cmd-np.array([r['command'] for r in records])).max())
            assert command_error==0 and np.all(actual[:,140]==50)
            assert max(errors)<1e-6 and max(goal_errors,default=0)<1e-12 and (actor_error is None or actor_error==0)
            rows.append(dict(episode=str(p.parent),ticks=len(records),own_stage_replay_exact=True,
                rebuilt_actor_max_abs=max(errors),own_goal_max_abs=max(goal_errors) if goal_errors else None,
                actual_actor_max_abs=actor_error,actual_command_max_abs=command_error,sapg50=True))
    assert len(rows)==24
    freeze=read(ROOT/'frozen16_registration.json')
    assert all(sha256(p)==h for p,h in freeze['source_sha256'].items())
    parity=[r for p in ROOT.glob('*/positive_*/bridge_parity.json') for r in read(p)]
    summary=read(PUBLIC/'summary.json')
    initial_max=max(max(p['initial_max_abs'].values()) for p in summary['pairing'])
    assert len(summary['pairing'])==16 and initial_max<1e-6
    result=dict(utc=time.time(),estimation_episodes=len(rows),estimation_ticks=sum(r['ticks'] for r in rows),rows=rows,
        frozen_sources_unchanged=True,initial_pair_max_abs=initial_max,bridge_parity_frames=len(parity),
        bridge_parity_max_obs=max(max(r['fields_max_abs'].values()) for r in parity),
        bridge_parity_max_action=max(r['action_max_abs'] for r in parity),
        first_estimate_capture_limitation='estimate01 numeric actor field logged the native actor before instrumentation; goal_est and callback timestamps were not saved there. Actual command and estimated actor history exist. Actor-input equality is not claimed for that pilot; all 16 frozen estimates have complete capture.')
    (PUBLIC/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
    return result

if __name__=='__main__':verify()
