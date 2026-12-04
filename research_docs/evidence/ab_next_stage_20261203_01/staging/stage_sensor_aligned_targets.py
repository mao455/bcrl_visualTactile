"""Stage unexecuted, sensor-conditioned teacher targets on existing train ticks.

No source data, inference code or policy parameters are modified. No validation
labels are replaced. Formal use requires a later explicit learning decision.
"""
import importlib.util, json, time
from pathlib import Path
from types import SimpleNamespace
import h5py, numpy as np, torch
from tools.ab_next_stage import ROOT, PROJECT, read
from tools.tight_fresh_expert_counterfactual import load_model
from visuotactile.compact import sha256
from visuotactile.precision import state_fp32
from visuotactile.position_control import processed_expert_target, ExpertPositionBridge
from visuotactile.training_resources import atomic_json

VERSION='sensor_conditioned_training_teacher_targets_v1'

def mapped_targets(clipped, previous, metadata):
    canonical=metadata['joint_order'];lab=metadata['joint_order_lab']
    permutation=torch.tensor([canonical.index(j) for j in lab]);inverse=permutation.argsort()
    limits=torch.tensor(metadata['joint_limits_rad']).reshape(29,2)
    path=PROJECT/'isaacsimenvs/tasks/play/utils/action_utils.py'
    spec=importlib.util.spec_from_file_location('sensor_teacher_native_mapping',path)
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    proxy=SimpleNamespace(device='cpu',num_envs=len(clipped),step_dt=metadata['control_dt'],
        cfg=SimpleNamespace(action=SimpleNamespace(**metadata['config']['action']),
            domain_randomization=SimpleNamespace(use_action_delay=False,action_delay_max=0)),
        _perm_canon_to_lab=permutation,_prev_targets=previous[:,permutation].clone(),
        _cur_targets=previous[:,permutation].clone(),_arm_joint_ids=torch.arange(7),
        _hand_joint_ids=torch.arange(7,29),_arm_lower=limits[permutation][:7,0],
        _arm_upper=limits[permutation][:7,1],_hand_lower=limits[permutation][7:,0],
        _hand_upper=limits[permutation][7:,1])
    native.apply_action_pipeline(proxy,clipped)
    _,target=processed_expert_target(previous,proxy._cur_targets[:,inverse],
                                    ExpertPositionBridge.speed_scheme,metadata['control_dt'])
    return target

@torch.no_grad()
def main():
    torch.set_num_threads(2);state_fp32();started=time.time()
    assert read(ROOT/'sensor_teacher_alignment_diagnostic.json')['complete']
    out=ROOT/'sensor_aligned_targets_staged_v1';out.mkdir(exist_ok=False)
    rear=ROOT/'recurrent_local_r04_A_e60_attempt01/A/backend/A'
    data=read(rear/'state_data/data.json');sensor=read(rear/'configuration.json')['residual_pair']['sensor_geometry']
    calibration=read(sensor['calibration'])
    geometry={v['identity']:v for v in read(Path(sensor['cache_root'])/'complete.json')['episodes']}
    session=read(ROOT/'session.json');assert sha256(session['expert_checkpoint'])==session['expert_sha256']
    atomic_json(out/'registration.json',dict(utc=started,version=VERSION,status='staged_only',
        train=data['splits']['train'],validation_unchanged=data['splits']['validation'],
        source_data_sha256=sha256(rear/'state_data/data.json'),sensor=sensor,
        expert_sha256=session['expert_sha256'],generator_sha256=sha256(__file__),
        formal_updates=0,new_physics=0,labels_admitted=0,final_test_opened=False,
        mask='Exactly the original executed-label mask; no additional prefix ticks',
        target='Unexecuted current sensor-conditioned teacher mean, clipped and mapped through native action processing plus existing arm0.5/hand1/hand2rad/s executor. No random action delay in this new deterministic target.',
        history='Teacher starts at zero at recorded tick0 and advances on every actual sensor history tick. Never provided as an online student input.'))
    teacher=load_model(Path(session['expert_checkpoint']),141,PROJECT);rows={};mapping_checks=[]
    original_index=read(rear/'nominal/index.json')
    for identity in data['splits']['train']:
        entry=data['entries'][identity];assert entry['split']=='train'
        assert sha256(entry['path'])==entry['source_sha256']
        record_path=rear/'nominal'/(identity+'.pt')
        assert sha256(record_path)==original_index['episodes'][identity]['sha256']
        record=torch.load(record_path,map_location='cpu',weights_only=False)
        previous=record['robot'][:,58:87];n=len(previous)
        numeric=Path(entry['path']).parent.parent/'numeric.h5'
        with h5py.File(numeric) as f:
            metadata=json.loads(f.attrs['metadata_json']);obs=f['episode/obs'];tr=f['episode/transition']
            proprio=torch.from_numpy(obs['proprio'][:n])
            assert torch.equal(torch.from_numpy(obs['actuator_target_rad'][:n]),previous)
            if identity in read(ROOT/'expert_temporal_dependence_registration.json')['identities']:
                raw=torch.from_numpy(tr['expert_raw_policy_mean_before_clip'][:]).clamp(-1,1)
                draw=torch.from_numpy(tr['expert_bridge_delay_rng_draw'][:]).long().reshape(-1)
                delayed=raw[(torch.arange(n)-draw).clamp_min(0)]
                mapped=mapped_targets(delayed,previous,metadata)
                original=torch.from_numpy(tr['dagger/expert_mapped_target_rad'][:])
                error=float((mapped-original).abs().max());assert error<=1e-6,(identity,error)
                mapping_checks.append(dict(identity=identity,original_recorded_delayed_target_max_abs_rad=error))
        g=geometry[identity];assert sha256(g['cache'])==g['cache_sha256']
        with np.load(g['cache']) as f:condition=torch.tensor(f['condition'].copy())
        assert len(condition)==n
        scales=torch.tensor(calibration['object_scale'],dtype=torch.float32).expand(n,3)
        actor=torch.cat([proprio[:,:58],previous,condition[:,:50],scales],-1).clamp(-10,10)
        assert actor.shape==(n,140)
        actor=torch.cat([actor,torch.full((n,1),50.)],-1)
        mus=teacher(dict(is_train=False,prev_actions=None,obs=actor,seq_length=n,
            rnn_states=teacher.get_default_rnn_state()))['mus']
        suggestion=mapped_targets(mus.clamp(-1,1),previous,metadata)
        mask=record['supervision_mask'].bool()
        from visuotactile.execution_learning import ideal_execution_bounds
        from visuotactile.position_control import REACHABLE_POSITION_EXECUTION
        bounds=ideal_execution_bounds(previous,record['limits'],REACHABLE_POSITION_EXECUTION)
        violation=torch.maximum(bounds[...,0]-suggestion,suggestion-bounds[...,1]).clamp_min(0)
        assert float(violation.max())<=1e-6
        path=out/(identity+'.npz')
        np.savez_compressed(path,suggestion_target=suggestion.numpy(),executed_mask=mask.numpy(),
            previous_target=previous.numpy(),sensor_teacher_clipped_mu=mus.clamp(-1,1).numpy())
        difference=(suggestion-record['target'])[mask]
        rows[identity]=dict(payload=str(path),payload_sha256=sha256(path),
            demonstration_sha256=entry['source_sha256'],numeric=str(numeric),numeric_sha256=sha256(numeric),
            geometry_cache_sha256=g['cache_sha256'],ticks=n,replaced_supervised_ticks=int(mask.sum()),
            original_target_sha256=original_index['episodes'][identity]['sha256'],
            arm_target_difference_mse_rad2=float(difference[:,:7].square().mean()),
            hand_target_difference_mse_rad2=float(difference[:,7:].square().mean()),
            maximum_bounds_roundoff_rad=float(violation.max()))
        print(identity,int(mask.sum()),flush=True)
    assert len(rows)==110 and sum(x['replaced_supervised_ticks'] for x in rows.values())==22422
    assert len(mapping_checks)==4 and not torch.cuda.is_initialized()
    manifest=dict(version=VERSION,utc=time.time(),scope='rear_training_only',executed=False,
        status='staged_only_no_formal_training',episodes=rows,expert_sha256=session['expert_sha256'],
        sensor_profile=sensor,geometry_complete_sha256=sensor['completion_sha256'],
        original_executed_labels_retained=True,additional_supervised_ticks=0,
        replaced_supervised_ticks=22422,validation_labels_replaced=0,
        mapping_checks=mapping_checks,wall_s=time.time()-started)
    atomic_json(out/'manifest.json',manifest)
    atomic_json(out/'profile.json',dict(version=VERSION,manifest=str(out/'manifest.json'),manifest_sha256=sha256(out/'manifest.json')))
    print(json.dumps(dict(staged=True,executed=False,replaced_supervised_ticks=22422,formal_updates=0,wall_s=manifest['wall_s'])))

if __name__=='__main__':main()
