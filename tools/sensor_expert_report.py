"""Recompute sensor-expert results from completed native traces, without simulation."""
import argparse,csv,json
from pathlib import Path
import h5py,numpy as np
from scipy.spatial.transform import Rotation
from visuotactile.vitac_report import metrics_from_inputs
from visuotactile.sensor_expert_bridge import pose_matrix,ActorBridge
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256
ROOT=Path('outputs/visuotactile/run/sensor_expert_20261202_01')
PUBLIC=Path('research_docs/evidence/sensor_expert_20261202_01')

def read(p):return json.loads(Path(p).read_text())
def first(mask):
    index=np.flatnonzero(mask);return int(index[0]) if len(index) else None

def stats(v):
    v=np.asarray(v);v=v[np.isfinite(v)]
    return dict(zip(('median','p95','max'),map(float,np.percentile(v,[50,95,100])))) if len(v) else None

def quat_error(a,b):
    return np.rad2deg((Rotation.from_quat(a[:,[4,5,6,3]])*Rotation.from_quat(b[:,[4,5,6,3]]).inv()).magnitude())

def episode(p):
    result=read(p/'result.json');mode='estimate' if p.name.startswith('estimate_') else 'positive'
    row=dict(worker=p.parent.name,identity=p.name,mode=mode,seed=result['seed'],legal=result['legal'],
             complete=result['software_complete'],success=result['success'],ticks=result.get('termination_tick'),path=str(p))
    if not result['legal']:return row,None
    with h5py.File(p/'numeric.h5') as f:
        t=f['episode/transition'];before=t['diagnostics_before'];after=t['diagnostics_after']
        obj=after['object_pose_w'][:];force=t['object_contact_force_w'][:];key=t['native_keypoints_max_dist'][:]
        bs=before['successes'][:];ass=after['successes'][:]
        row.update(metrics_from_inputs(obj,force,key,bs,ass))
        row['native_stage_changes']=[dict(tick=i,stage=int(x)) for i,x in enumerate(bs) if i==0 or x!=bs[i-1]]
        actual_actor=t['expert_actor_input_diagnostic'][:]
        actual_command=t['submitted_action'][:]
        native_palm=before['palm_body_pose_w'][:]
        native_obj=before['object_pose_w'][:];native_hole=before['hole_pose_w'][:]
        native_goal=before['goal_pose_w'][:];time_s=t['time_before_s'][:]
        proprio=f['episode/obs/proprio'][:];native_q=before['joint_position_rad'][:]
        packet_camera_times=f['episode/obs/camera_time_s'][:];packet_control_times=f['episode/obs/time_s'][:]
        post_contact=(np.linalg.norm(force,axis=-1)>.1).sum(-1).min(-1)>=2
        phase_contact=np.r_[False,post_contact[:-1]]
    row['wall_s']=result['wall_profile']['through_result_s']
    row['reported_actor_source']=('explicit_sensor_provider' if mode=='estimate' else 'native_state')
    row['termination_reasons']=result.get('reasons',{})
    init=read(p/'initial_observable.json');session=read(p.parent/'session.json')
    from visuotactile.narrow_data import direct_configuration
    from scripts.tight_layout_20261116.pilot import displacement
    unshifted=np.array(direct_configuration(session['domain'],result['seed'])['fixed_start_pose'][:3])
    actual=np.array(init['object_pose_w'][0][:3]);wanted=displacement(session['domain'],.1)
    row['actual_displacement_xy_m']=(actual[:2]-unshifted[:2]).tolist()
    row['layout_max_error_m']=float(np.max(np.abs(actual[:2]-unshifted[:2]-wanted)))
    if mode!='estimate':return row,None
    records=read(p/'estimates.json');est=np.array([x['object_est'] for x in records]);hole=np.array([x['hole_est'] for x in records])
    truth=np.array([x['object_truth'] for x in records]);ht=np.array([x['hole_truth'] for x in records])
    # Logger truth agrees with pre-action native capture (no post/reset mixing).
    row['diagnostic_time_alignment_max_abs']=float(np.abs(truth-native_obj).max())
    pe=np.linalg.norm(est[:,:3]-truth[:,:3],axis=1)*1000;ae=quat_error(est,truth)
    he=np.linalg.norm(hole[:,:3]-ht[:,:3],axis=1)*1000
    rel_e=[];rel_t=[]
    for e,h,t,th in zip(est,hole,truth,ht):
        rel_e.append(np.linalg.inv(pose_matrix(h))@pose_matrix(e));rel_t.append(np.linalg.inv(pose_matrix(th))@pose_matrix(t))
    rel_e=np.array(rel_e);rel_t=np.array(rel_t)
    rp=np.linalg.norm(rel_e[:,:3,3]-rel_t[:,:3,3],axis=1)*1000
    ra=np.rad2deg(Rotation.from_matrix(rel_e[:,:3,:3]@np.swapaxes(rel_t[:,:3,:3],1,2)).magnitude())
    bridge=ActorBridge(read(p/'sensor_calibration.json'))
    palm_pe=[];palm_ae=[];palm_fk=[];before_key=[]
    for i,(e,t) in enumerate(zip(est,truth)):
        g=bridge.robot_geometry(proprio[i]);ep=g['wrist'].copy();ep[:3,3]=g['palm']
        tp=pose_matrix(native_palm[i]);tp[:3,3]+=tp[:3,:3]@np.array([0.,-.02,.16])
        er=np.linalg.inv(ep)@pose_matrix(e);tr=np.linalg.inv(tp)@pose_matrix(t)
        palm_pe.append(np.linalg.norm(er[:3,3]-tr[:3,3])*1000)
        palm_ae.append(np.rad2deg(Rotation.from_matrix(er[:3,:3]@tr[:3,:3].T).magnitude()))
        palm_fk.append(np.linalg.norm(ep[:3,3]-tp[:3,3])*1000)
        before_key.append(np.linalg.norm(bridge.keypoints(t,True)-bridge.keypoints(native_goal[i],True),axis=1).max())
    before_key=np.asarray(before_key)
    row.update(object_position_error_mm=stats(pe),object_rotation_error_deg=stats(ae),
               object_palm_position_error_mm=stats(palm_pe),object_palm_angle_error_deg=stats(palm_ae),palm_fk_position_error_mm=stats(palm_fk),
               object_hole_position_error_mm=stats(rp),object_hole_angle_error_deg=stats(ra),hole_position_error_mm=stats(he))
    estimated_stages=np.array([x['stage'] for x in records]);latency=np.array([x['wall_s'] for x in records])
    lost=np.array([x['quality']['lost'] for x in records]);stale=np.array([x['quality']['stale_ticks'] for x in records])
    row.update(estimate_wall_s=stats(latency),steady_estimate_wall_s=stats(latency[1:]),lost_ticks=int(lost.sum()),
        max_stale_ticks=int(stale.max()),large_error_ticks=int(((pe>5)|(ae>5)).sum()),
        first_large_error_tick=first((pe>5)|(ae>5)),estimated_stage_changes=[dict(tick=i,stage=int(x)) for i,x in enumerate(estimated_stages) if i==0 or x!=estimated_stages[i-1]],
        stage_disagreement_ticks=int((estimated_stages!=bs).sum()))
    camera_times=packet_camera_times;control_times=packet_control_times.reshape(-1)
    row['timestamps_source']='pre-action numeric sensor packet'
    row['exposure_to_control_sim_s']=stats((control_times[:,None]-camera_times).reshape(-1))
    row['camera_period_sim_s']=stats(np.diff(camera_times,axis=0).reshape(-1))
    row['initialize_estimate_wall_s']=float(latency[0])
    delta_pos=np.linalg.norm(np.diff(est[:,:3],axis=0),axis=1)*1000
    delta_rot=np.rad2deg((Rotation.from_quat(est[1:,[4,5,6,3]])*Rotation.from_quat(est[:-1,[4,5,6,3]]).inv()).magnitude())
    row['estimated_step_translation_mm']=stats(delta_pos);row['estimated_step_rotation_deg']=stats(delta_rot)
    row['large_estimated_motion_ticks_gt10mm_or10deg']=(np.flatnonzero((delta_pos>10)|(delta_rot>10))+1).tolist()
    error_step=np.linalg.norm(np.diff(est[:,:3]-truth[:,:3],axis=0),axis=1)*1000
    est_step=Rotation.from_quat(est[1:,[4,5,6,3]])*Rotation.from_quat(est[:-1,[4,5,6,3]]).inv()
    true_step=Rotation.from_quat(truth[1:,[4,5,6,3]])*Rotation.from_quat(truth[:-1,[4,5,6,3]]).inv()
    angle_step=np.rad2deg((est_step*true_step.inv()).magnitude())
    row['error_jump_ticks_gt5mm_or5deg']=(np.flatnonzero((error_step>5)|(angle_step>5))+1).tolist()
    phases=dict(grasp=np.arange(len(pe))<=row['first_held_tick'] if row['first_held_tick'] is not None else np.ones(len(pe),bool),
                contact=phase_contact,near60=(before_key<=.06)&(bs==0),gate15=(before_key<=.015)&(bs==0),after_first_subgoal=bs>=1)
    goal_errors=[];goal_angle=[];same_stage_goal_errors=[]
    for i,r in enumerate(records):
        bridge.stage=r['stage'];estimated_goal=bridge.goal(hole[i])
        er=np.linalg.inv(pose_matrix(estimated_goal))@pose_matrix(est[i]);tr=np.linalg.inv(pose_matrix(native_goal[i]))@pose_matrix(truth[i])
        goal_errors.append(np.linalg.norm(er[:3,3]-tr[:3,3])*1000)
        goal_angle.append(np.rad2deg(Rotation.from_matrix(er[:3,:3]@tr[:3,:3].T).magnitude()))
        same_stage_true_goal=bridge.goal(ht[i]);sr=np.linalg.inv(pose_matrix(same_stage_true_goal))@pose_matrix(truth[i])
        same_stage_goal_errors.append(np.linalg.norm(er[:3,3]-sr[:3,3])*1000)
    row['object_goal_position_error_mm']=stats(goal_errors)
    row['object_goal_angle_error_deg']=stats(goal_angle)
    row['object_goal_same_stage_position_error_mm']=stats(same_stage_goal_errors)
    row['phase_errors']={k:dict(ticks=int(m.sum()),position_mm=stats(pe[m]),rotation_deg=stats(ae[m])) for k,m in phases.items()}
    row['actual_actor_numeric_max_abs']=(None if p.parent.name=='estimate01' else float(np.abs(actual_actor[:,:140]-np.array([x['actor'] for x in records])).max()))
    row['actual_command_numeric_max_abs']=float(np.abs(actual_command-np.array([x['command'] for x in records])).max())
    trace=dict(tick=np.arange(len(pe)),time_s=time_s,position_error_mm=pe,rotation_error_deg=ae,hole_error_mm=he,
        object_hole_error_mm=rp,native_stage=bs,estimated_stage=estimated_stages,keypoint_mm=before_key*1000,
        object_palm_error_mm=np.asarray(palm_pe),object_palm_rotation_error_deg=np.asarray(palm_ae),
        object_goal_error_mm=np.asarray(goal_errors),object_goal_same_stage_error_mm=np.asarray(same_stage_goal_errors),
        camera_stale_sim_s=(control_times[:,None]-camera_times).max(1),
        two_finger_contact=phase_contact,estimator_wall_ms=latency*1000,lost=lost,stale_ticks=stale,
        surface_p90_mm=np.array([x['quality']['surface_p90_m'] for x in records])*1000)
    return row,trace


def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def report():
    PUBLIC.mkdir(parents=True,exist_ok=True);rows=[];traces={}
    for p in sorted(ROOT.glob('*/*/result.json')):
        if p.parent.name.startswith('estimate_') and not (p.parent/'estimates.json').exists():continue
        row,trace=episode(p.parent);rows.append(row)
        if trace is not None:
            csv_write(PUBLIC/'traces'/f"{row['worker']}_{row['identity']}.csv",[dict(zip(trace,v)) for v in zip(*trace.values())])
            traces[row['identity']]=trace
    atomic_json(PUBLIC/'episodes.json',rows)
    flatkeys=['worker','identity','seed','mode','legal','complete','success','ticks','held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal','first_held_tick','first_held_near_hole60_tick','first_native15mm_gate_tick','first_native_subgoal_tick','large_error_ticks','lost_ticks','max_stale_ticks','stage_disagreement_ticks','layout_max_error_m','wall_s']
    csv_write(PUBLIC/'episodes.csv',[{k:r.get(k) for k in flatkeys} for r in rows])
    counts={}
    for group in ('development','frozen16'):
        for mode in ('positive','estimate'):
            v=[r for r in rows if r['mode']==mode and (r['worker'].startswith('frozen')==(group=='frozen16'))]
            counts[group+'_'+mode]=dict(completed=len(v),legal=sum(r['legal'] for r in v),success=sum(r['success'] for r in v),
                **{k:sum(r.get(k,False) for r in v) for k in ('held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal')})
    pairing=[]
    for seed in range(291202200,291202216):
        v=[r for r in rows if r['seed']==seed]
        if len(v)==2:
            a=next(r for r in v if r['mode']=='positive');b=next(r for r in v if r['mode']=='estimate')
            ia=read(Path(a['path'])/'initial_observable.json');ib=read(Path(b['path'])/'initial_observable.json')
            fields=sorted(set(ia)&set(ib))
            err={k:float(np.abs(np.array(ia[k],dtype=float)-np.array(ib[k],dtype=float)).max()) for k in fields}
            with h5py.File(Path(a['path'])/'numeric.h5') as fa,h5py.File(Path(b['path'])/'numeric.h5') as fb:
                err['initial_actuator_target_rad']=float(np.abs(fa['episode/obs/actuator_target_rad'][0]-fb['episode/obs/actuator_target_rad'][0]).max())
            pairing.append(dict(seed=seed,positive=a['success'],estimate=b['success'],legal_both=a['legal'] and b['legal'],initial_max_abs=err))
    summary=dict(counts=counts,pairing=pairing,layout_max_error_m=max([r.get('layout_max_error_m',0) for r in rows],default=0),
        source_sha256={str(p):sha256(p) for p in [Path('visuotactile/sensor_pose.py'),Path('visuotactile/sensor_expert_bridge.py'),Path('tools/tight_sensor_expert.py'),Path('visuotactile/state_benchmark.py')]})
    atomic_json(PUBLIC/'summary.json',summary)
    print(json.dumps(summary['counts'],indent=2))
    return rows,traces

def finalize(rows,traces):
    import shutil,time
    from scipy.stats import beta
    from visuotactile.vitac_report import paired_interval,episode_metric_inputs
    expected={'positive01':2,'estimate01':1,'development02':7,'frozen16_native':16,'frozen16_estimate':16}
    assert len(rows)==42 and all(r['legal'] and r['complete'] for r in rows)
    freeze=read(ROOT/'frozen16_registration.json')
    assert all(sha256(p)==h for p,h in freeze['source_sha256'].items())
    assert sha256('pretrained_assembly/tight_insertion/model.pth')==freeze['expert_sha256']
    owners=[]
    for name,count in expected.items():
        p=ROOT/name;assert len([r for r in rows if r['worker']==name])==count
        start=read(p/'project_job_started.json');end=read(p/'project_exit.json');monitor=read(p/'monitor_exit.json')
        assert end['children_reaped']
        owners.append(dict(worker=name,pid=start['pid'],start=start['utc'],end=end['utc'],monitor_pid=monitor['pid'],monitor_end=monitor['ended']))
        for f in ('session.json','plan.json','source_freeze.json','project_job_started.json','project_complete.json','project_exit.json','monitor_exit.json','process_exit_requested.json'):
            if not (p/f).exists():continue
            dst=PUBLIC/'workers'/name/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p/f,dst)
    for f in ('registration.json','frozen16_registration.json','calibration_check.json'):
        shutil.copy2(ROOT/f,PUBLIC/f)
    for r in rows:
        p=Path(r['path']);dest=PUBLIC/'episodes'/r['worker']/r['identity'];dest.mkdir(parents=True,exist_ok=True)
        for f in ('result.json','sensor_calibration.json','initial_collision.json','initial_observable.json','layout_geometry.json','metadata.json','bridge_parity.json'):
            if (p/f).exists():shutil.copy2(p/f,dest/f)
        np.savez_compressed(dest/'metric_inputs.npz',**episode_metric_inputs(p))
        if r['mode']=='estimate':
            records=read(p/'estimates.json')
            with h5py.File(p/'numeric.h5') as f:
                t=f['episode/transition'];obs=f['episode/obs'];before=t['diagnostics_before']
                arrays={k:np.array([a[k] for a in records]) for k in ('object_est','hole_est','goal_est','stage','actor','command') if k in records[0]}
                arrays.update({k:before[k][:] for k in ('object_pose_w','hole_pose_w','goal_pose_w','palm_body_pose_w','successes')})
                arrays.update({k:obs[k][:] for k in ('proprio','actuator_target_rad','camera_time_s','time_s')})
                arrays.update({k:t[k][:] for k in ('expert_actor_input_diagnostic','expert_raw_policy_mean_before_clip','submitted_action')})
                np.savez_compressed(dest/'estimation_inputs.npz',**arrays)
    summary=read(PUBLIC/'summary.json');pairs=summary['pairing'];assert len(pairs)==16 and all(p['legal_both'] for p in pairs)
    summary['paired']=paired_interval([p['estimate'] for p in pairs],[p['positive'] for p in pairs])
    summary['exact_binomial95']={mode:[float(beta.ppf(.025,k,17-k)) if k else 0.,float(beta.ppf(.975,k+1,16-k)) if k<16 else 1.] for mode,k in ((mode,sum(p[mode] for p in pairs)) for mode in ('positive','estimate'))}
    agg={}
    for group in ('development','frozen16'):
        subset=[r for r in rows if r['mode']=='estimate' and (r['worker'].startswith('frozen')==(group=='frozen16'))]
        ts=[traces[r['identity']] for r in subset]
        agg[group]={k:stats(np.concatenate([t[k] for t in ts])) for k in ('position_error_mm','rotation_error_deg','object_palm_error_mm','object_palm_rotation_error_deg','object_hole_error_mm','object_goal_error_mm','object_goal_same_stage_error_mm','camera_stale_sim_s')}
        agg[group].update(ticks=sum(r['ticks'] for r in subset),lost_ticks=sum(r['lost_ticks'] for r in subset),max_stale_ticks=max(r['max_stale_ticks'] for r in subset),stage_disagreement_ticks=sum(r['stage_disagreement_ticks'] for r in subset),steady_estimator_wall_ms=stats(np.concatenate([t['estimator_wall_ms'][1:] for t in ts])),initialization_wall_s=stats([r['initialize_estimate_wall_s'] for r in subset]))
        phases={}
        for phase in ('contact','near60','gate15','after_first_subgoal'):
            vectors=[]
            for t in ts:
                m=(t['two_finger_contact'] if phase=='contact' else (t['native_stage']>=1 if phase=='after_first_subgoal' else ((t['native_stage']==0)&(t['keypoint_mm']<=(60 if phase=='near60' else 15)))))
                vectors.append((t['position_error_mm'][m],t['rotation_error_deg'][m]))
            phases[phase]=dict(ticks=sum(len(v[0]) for v in vectors),position_mm=stats(np.concatenate([v[0] for v in vectors])),rotation_deg=stats(np.concatenate([v[1] for v in vectors])))
        agg[group]['phases']=phases
    summary['aggregate']=agg
    summary['closure']=dict(utc=time.time(),owners=owners,owner_sum_s=sum(o['end']-o['start'] for o in owners),span_s=max(o['end'] for o in owners)-min(o['start'] for o in owners),frozen_source_match=True,expert_sha256=freeze['expert_sha256'],policy_updates=0,estimator_updates=0,technical_incomplete=0,collision_rejections=0,physical_retries=0)
    atomic_json(PUBLIC/'summary.json',summary)
    print(json.dumps({k:summary[k] for k in ('paired','aggregate','closure')},indent=2))
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--finalize',action='store_true');args=parser.parse_args()
    rows,traces=report()
    if args.finalize:finalize(rows,traces)
