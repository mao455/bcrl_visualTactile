"""Compare recorded and sensor-only teacher input histories; no new labels/run."""
import json, time
from pathlib import Path
import h5py, numpy as np, torch
from tools.ab_next_stage import ROOT, PROJECT, read
from tools.tight_fresh_expert_counterfactual import load_model
from visuotactile.compact import sha256
from visuotactile.precision import state_fp32
from visuotactile.local_feedback_adapter import CENTER_PROFILE, measured_gate
from visuotactile.training_resources import atomic_json

def stats(x):
    a = np.asarray(x)
    return dict(n=int(a.size), p50=float(np.quantile(a,.5)),
                p95=float(np.quantile(a,.95)), maximum=float(a.max()),
                rms=float(np.sqrt(np.mean(a*a))))

@torch.no_grad()
def main():
    torch.set_num_threads(2); state_fp32(); started=time.time()
    rear=ROOT/'recurrent_local_r04_A_e60_attempt01/A/backend/A'
    data=read(rear/'state_data/data.json')
    sensor=read(rear/'configuration.json')['residual_pair']['sensor_geometry']
    calibration=read(sensor['calibration'])
    geometry={v['identity']:v for v in read(Path(sensor['cache_root'])/'complete.json')['episodes']}
    selected=read(ROOT/'expert_temporal_dependence_registration.json')['identities']+data['splits']['validation']
    registration=ROOT/'sensor_teacher_alignment_registration.json'
    assert not registration.exists()
    atomic_json(registration,dict(utc=started,identities=selected,
        scope='Same four preregistered training sources plus all six fixed validation families. Offline diagnostic only; no label overlay or policy update.',
        formal_updates=0,new_physics=0,labels_added=0,final_test_opened=False,
        source_sha256=sha256(__file__),data_sha256=sha256(rear/'state_data/data.json'),sensor=sensor))
    session=read(ROOT/'session.json');assert sha256(session['expert_checkpoint'])==session['expert_sha256']
    model=load_model(Path(session['expert_checkpoint']),141,PROJECT)
    rows=[]
    for identity in selected:
        entry=data['entries'][identity];assert sha256(entry['path'])==entry['source_sha256']
        numeric=Path(entry['path']).parent.parent/'numeric.h5'
        with h5py.File(numeric) as f:
            tr=f['episode/transition'];obs=f['episode/obs']
            recorded=torch.from_numpy(tr['expert_actor_input_diagnostic'][:])
            actual=torch.from_numpy(tr['expert_raw_policy_mean_before_clip'][:])
            proprio=torch.from_numpy(obs['proprio'][:len(recorded)])
            previous=torch.from_numpy(obs['actuator_target_rad'][:len(recorded)])
            valid=(torch.from_numpy(tr['dagger/expert_label_valid'][:]).bool()
                   if 'dagger' in tr else torch.ones(len(recorded),dtype=torch.bool))
        cache=geometry[identity];assert sha256(cache['cache'])==cache['cache_sha256']
        with np.load(cache['cache']) as f:condition=torch.tensor(f['condition'].copy())
        assert len(condition)==len(recorded)
        scale=torch.tensor(calibration['object_scale'],dtype=torch.float32).expand(len(recorded),3)
        observed=torch.cat([proprio[:,:58],previous,condition[:,:50],scale],-1).clamp(-10,10)
        assert observed.shape==(len(recorded),140)
        observed=torch.cat([observed,torch.full((len(recorded),1),50.)],-1)
        def infer(actor):
            return model(dict(is_train=False,prev_actions=None,obs=actor,
                seq_length=len(actor),rnn_states=model.get_default_rnn_state()))['mus']
        replay=infer(recorded);replay_error=float((replay-actual).abs().max())
        assert replay_error<1e-4,(identity,replay_error)
        prediction=infer(observed)
        delta=(prediction.clamp(-1,1)-replay.clamp(-1,1)).abs()
        gate=measured_gate(condition,CENTER_PROFILE)
        for name,mask in [('all',torch.ones(len(recorded),dtype=torch.bool)),
                          ('executed_labels',valid),('reliable_center_labels',valid&(gate>0))]:
            if not mask.any():continue
            rows.append(dict(identity=identity,split=entry['split'],region=name,ticks=int(mask.sum()),
                actual_teacher_replay_max_abs=replay_error,
                input_first87=stats((observed[mask,:87]-recorded[mask,:87]).numpy()),
                input_geometry50=stats((observed[mask,87:137]-recorded[mask,87:137]).numpy()),
                arm_clipped_action_difference=stats(delta[mask,:7].numpy()),
                hand_clipped_action_difference=stats(delta[mask,7:].numpy())))
        print(identity,replay_error,flush=True)
    assert not torch.cuda.is_initialized()
    atomic_json(ROOT/'sensor_teacher_alignment_diagnostic.json',dict(complete=True,utc=time.time(),
        wall_s=time.time()-started,rows=rows,formal_updates=0,new_physics=0,labels_added=0,
        final_test_opened=False,expert_sha256=session['expert_sha256'],
        scope='Teacher recurrent history independently starts at tick0 for each input stream. Sensor stream uses recorded allowed proprio/previous target, cached RGB-D/FK condition50, static object scale and fixed SAPG50; no truth supplied to sensor stream. Difference is in clipped native action units, not rad; includes perception and native observation-noise/delay differences. Does not prove which labels are better, realizability, autonomous recovery, or a causal bottleneck.'))

if __name__=='__main__':main()
