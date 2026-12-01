"""Offline command/FK/slip audit from actual development histories only."""
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .kinematics import EncoderKinematics
from .position_control import project_processed_position_targets
from .vitac_report import metrics_from_inputs,write_csv
from .training_resources import atomic_json


def transform(pose):
    pose=np.asarray(pose);out=np.broadcast_to(np.eye(4),(*pose.shape[:-1],4,4)).copy()
    out[...,:3,:3]=Rotation.from_quat(pose[...,[4,5,6,3]].reshape(-1,4)).as_matrix().reshape(*pose.shape[:-1],3,3)
    out[...,:3,3]=pose[...,:3];return out


def angle(matrix):
    return np.rad2deg(Rotation.from_matrix(matrix.reshape(-1,3,3)).magnitude()).reshape(matrix.shape[:-2])


def relative(a,b):return np.linalg.inv(a)@b


def audit(directory,destination):
    directory=Path(directory);destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    meta=json.loads((directory/'metadata.json').read_text());result=json.loads((directory/'result.json').read_text())
    if result['seed'] not in (28817000,28817004,28817008,28817016,28817001,28817002):raise ValueError('Fixed diagnostic group only')
    with h5py.File(directory/'numeric.h5') as f:
        tr=f['episode/transition'];data={}
        def visit(name,v):
            if isinstance(v,h5py.Dataset):data[name]=v[:]
        tr.visititems(visit)
        obs={k:f['episode/obs/'+k][:] for k in ('time_s','contact_time_s','camera_time_s','actuator_target_rad','contact_substeps_local_N','contact_substeps_w_N','contact_valid')}
    before=lambda k:data['diagnostics_before/'+k];after=lambda k:data['diagnostics_after/'+k]
    n=len(data['step_id']);q=before('joint_position_rad');qafter=after('joint_position_rad')
    execution=dict(np.load(directory/'execution_steps.npz'));blocks=np.load(directory/'plans.npz')['plans']
    assert blocks.shape==(n,100,29),blocks.shape
    raw=blocks[:,0];previous1=np.concatenate((raw[:1],blocks[:-1,1]));selected=execution['selected'];projected=execution['projected']
    expected=project_processed_position_targets(torch.tensor(raw),torch.tensor(execution['previous_actuator']),torch.tensor(meta['joint_limits_rad'][0]),meta['execution_adapter']).numpy()
    palm=transform(before('palm_body_pose_w'));palma=transform(after('palm_body_pose_w'));obj=transform(before('object_pose_w'));obja=transform(after('object_pose_w'))
    hole=transform(before('hole_pose_w'));goal=transform(before('goal_pose_w'));base=transform(before('base_pose_w'))
    fk=EncoderKinematics(meta['config']['assets']['robot_urdf'],meta['joint_order'],['iiwa14_link_7'])
    def palm_fk(qq):
        p,r=fk(torch.tensor(qq,dtype=torch.float64));a=np.broadcast_to(np.eye(4),(n,4,4)).copy()
        a[:,:3,3]=p[:,0].numpy();a[:,:3,:3]=r[:,0].numpy();return base@a
    actual_fk=palm_fk(q);fkerror=np.linalg.norm(actual_fk[:,:3,3]-palm[:,:3,3],axis=-1)*1000
    fkrot=angle(relative(actual_fk,palm)[:,:3,:3])
    if fkerror.max()>.3 or fkrot.max()>.1:raise ValueError(('FK validation failed',fkerror.max(),fkrot.max()))
    # Reward keypoints: exact native fixed-size four corners in object/goal axes.
    reward=meta['config']['reward'];assert reward['fixed_size_keypoint_reward']
    offsets=np.asarray([(1,1,1),(1,1,-1),(-1,-1,1),(-1,-1,-1)])*.5*reward['keypoint_scale']*np.asarray(reward['fixed_size'])
    def key(t):
        points=t[:,:3,3,None]+t[:,:3,:3]@offsets.T
        targets=goal[:,:3,3,None]+goal[:,:3,:3]@offsets.T
        return np.linalg.norm(points-targets,axis=1).max(-1)*1000
    currentkey=key(obj);nextkey=key(obja)
    native=data['native_keypoints_max_dist']*1000
    same=np.all(before('goal_pose_w')==after('goal_pose_w'),axis=-1)&(before('successes')==after('successes'))
    keyerror=np.max(np.abs(nextkey[same]-native[same])) if same.any() else None
    inner=relative(palm,obj);innera=relative(palma,obja)
    shift=np.linalg.norm(innera[:,:3,3]-inner[:,:3,3],axis=-1)*1000
    turn=angle(relative(inner,innera)[:,:3,:3])
    vectors={};intents={};derived={}
    # Reuse the original native converter offline, with its delay already selected.
    from types import SimpleNamespace
    import ast
    source=Path('isaacsimenvs/tasks/play/utils/action_utils.py').read_text()
    function=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='apply_action_pipeline')
    scope=dict(torch=torch);exec(compile(ast.Module(body=[function],type_ignores=[]),'<native_action_pipeline>','exec'),scope)
    apply_action_pipeline=scope['apply_action_pipeline']
    from .position_control import processed_expert_target,ExpertPositionBridge
    def expert_map(actions):
        lim=torch.tensor(meta['joint_limits_rad'][0]);prev=torch.tensor(execution['previous_actuator'])
        proxy=SimpleNamespace(device='cpu',num_envs=n,step_dt=1/60,
            _perm_canon_to_lab=torch.arange(29),_arm_joint_ids=torch.arange(7),_hand_joint_ids=torch.arange(7,29),
            _arm_lower=lim[:7,0],_arm_upper=lim[:7,1],_hand_lower=lim[7:,0],_hand_upper=lim[7:,1],
            _prev_targets=prev.clone(),_cur_targets=prev.clone(),
            cfg=SimpleNamespace(action=SimpleNamespace(**meta['config']['action']),
                domain_randomization=SimpleNamespace(use_action_delay=False,action_delay_max=0)))
        apply_action_pipeline(proxy,torch.tensor(actions))
        return processed_expert_target(prev,proxy._cur_targets,ExpertPositionBridge.speed_scheme,1/60)[1].numpy()
    expert_current=expert_map(data['dagger/expert_clipped_action'])
    expert_delayed_replay=expert_map(data['dagger/expert_delayed_action'])
    expert_map_error=float(np.abs(expert_delayed_replay-data['dagger/expert_mapped_target_rad']).max())
    if expert_map_error>1e-6:raise ValueError(('Native expert map replay failed',expert_map_error))

    # Each target starts from the same measured q. Freeze ONLY this tick's palm-object transform.
    for name,qq in [('raw',raw),('previous1',previous1),('selected',selected),('projected',projected),('requested',data['position_requested_rad']),('expert',data['dagger/expert_mapped_target_rad']),('expert_current',expert_current)]:
        commanded=palm_fk(qq);predicted=commanded@relative(actual_fk,obj)
        intents[name]=key(predicted)-currentkey
        vectors[name]=(np.swapaxes(hole[:,:3,:3],1,2)@(commanded[:,:3,3]-actual_fk[:,:3,3])[...,None])[...,0]*1000
        derived[name+'_palm_hole_mm']=relative(hole,commanded)[:,:3,3]*1000
    actual_palm_vector=(np.swapaxes(hole[:,:3,:3],1,2)@(palma[:,:3,3]-palm[:,:3,3])[...,None])[...,0]*1000
    actual_obj_vector=(np.swapaxes(hole[:,:3,:3],1,2)@(obja[:,:3,3]-obj[:,:3,3])[...,None])[...,0]*1000
    palm_only=palma@inner
    held=np.zeros(n,bool);count=(np.linalg.norm(data['object_contact_force_w'],axis=-1)>.1).sum(-1).min(-1)
    if n>=48:
        good=(count>=2)&(after('object_pose_w')[:,2]>=np.median(after('object_pose_w')[24:48,2])+.02)
        for t in range(47,n):held[t]=good[t-11:t+1].all()
    stage=before('successes');same0=same&(stage==0);near=held&same0&(native<=60);gate=same0&(native<=15)
    # Explicit hole axis is local -Z (down into the plate); peg tip insertion axis is local -X.
    relobj=relative(hole,obja);relpalm=relative(hole,palma)
    axis=-relobj[:,:3,0];axisangle=np.rad2deg(np.arccos(np.clip(-axis[:,2],-1,1)))
    rawsteps=dict(goal_index_after=after('successes'),expert_current_absolute_rad=expert_current,goal_hole_position_mm=relative(hole,goal)[:,:3,3]*1000,goal_world_pose=before('goal_pose_w'),hole_world_pose=before('hole_pose_w'),palm_world_before=before('palm_body_pose_w'),palm_world_after=after('palm_body_pose_w'),object_world_before=before('object_pose_w'),object_world_after=after('object_pose_w'),base_world_pose=before('base_pose_w'),raw_slot0_rad=raw,previous_block1_absolute_rad=previous1,selected_rad=selected,projected_rad=projected,
        anchor_q_rad=q,q_after_rad=qafter,previous_actuator_rad=execution['previous_actuator'],requested_rad=data['position_requested_rad'],applied_rad=data['position_applied_rad'],
        actuator_substep_targets_rad=data['actuator_substep_target_rad'],joint_substep_before_rad=data['joint_substep_before_rad'],joint_substep_after_rad=data['joint_substep_after_rad'],
        palm_hole_position_mm=relpalm[:,:3,3]*1000,palm_hole_rotation_deg=Rotation.from_matrix(relpalm[:,:3,:3]).as_rotvec()*180/np.pi,
        object_palm_position_mm=innera[:,:3,3]*1000,object_palm_rotation_deg=Rotation.from_matrix(innera[:,:3,:3]).as_rotvec()*180/np.pi,
        object_hole_position_mm=relobj[:,:3,3]*1000,object_axis_angle_deg=axisangle,force_N=data['object_contact_force_w'],
        palm_translation_hole_mm=actual_palm_vector,object_translation_hole_mm=actual_obj_vector,
        palm_object_step_slip_mm=shift,palm_object_step_turn_deg=turn,palm_only_key_change_mm=key(palm_only)-currentkey,
        time_before_s=data['time_before_s'],time_after_s=data['time_after_s'],contact_time_after_s=data['contact_time_after_s'],
        key_mm=native,key_before_mm=currentkey,held12=held,stage=stage,**obs,**derived,**{k+'_key_intent_mm':v for k,v in intents.items()})
    for k,v in data.items():
        if k.startswith('dagger/'):rawsteps[k.replace('/','__')]=v
    np.savez_compressed(destination/'command_geometry.npz',**rawsteps)
    first=lambda mask: int(np.flatnonzero(mask)[0]) if np.any(mask) else None
    closest=int(np.flatnonzero(same0)[np.argmin(native[same0])]) if same0.any() else None
    nearest_after_near=int(np.flatnonzero(same0&(np.arange(n)>=first(near)))[np.argmin(native[same0&(np.arange(n)>=first(near))])]) if near.any() else None
    start=nearest_after_near
    rise=next((t for t in range(start+1,n-2) if same0[t:t+3].all() and (np.diff(native[t-1:t+3])>0.001).all()),None) if start is not None else None
    exit60=first(same0&(np.arange(n)>start)&(native>60)) if start is not None else None
    heldloss=first(same0&(np.arange(n)>start)&~held) if start is not None else None
    metric=metrics_from_inputs(after('object_pose_w'),data['object_contact_force_w'],data['native_keypoints_max_dist'],stage,after('successes'))
    rows=[]
    for t in range(n):
        rows.append(dict(tick=t,time_before_s=float(data['time_before_s'][t]),time_after_s=float(data['time_after_s'][t]),stage=int(stage[t]),held12=bool(held[t]),key_mm=float(native[t]),
            lateral_mm=float(np.linalg.norm(relobj[t,:2,3])*1000),axial_down_mm=float(-relobj[t,2,3]*1000),axis_angle_deg=float(axisangle[t]),
            **{k+'_intent_mm':float(v[t]) for k,v in intents.items()},actual_key_change_mm=float(nextkey[t]-currentkey[t]),palm_only_key_change_mm=float(key(palm_only)[t]-currentkey[t]),
            palm_dx_mm=float(actual_palm_vector[t,0]),palm_dy_mm=float(actual_palm_vector[t,1]),palm_dz_mm=float(actual_palm_vector[t,2]),
            object_dx_mm=float(actual_obj_vector[t,0]),object_dy_mm=float(actual_obj_vector[t,1]),object_dz_mm=float(actual_obj_vector[t,2]),
            slip_mm=float(shift[t]),slip_deg=float(turn[t]),contact_fingers=int(count[t]),
            arm_tracking_max_rad=float(np.abs(qafter[t,:7]-data['target_after_rad'][t,:7]).max()),hand_tracking_max_rad=float(np.abs(qafter[t,7:]-data['target_after_rad'][t,7:]).max())))
    write_csv(destination/'ticks.csv',rows)
    report=dict(seed=result['seed'],directory=str(directory),success=result['success'],steps=n,**metric,
        nearest_tick=closest,nearest_after_held60_tick=start,rise_tick=rise,exit60_tick=exit60,held_loss_tick=heldloss,
        retreat_after_nearest_mm=float(native[exit60]-native[start]) if exit60 is not None else None,
        fk_position_max_mm=float(fkerror.max()),fk_orientation_max_deg=float(fkrot.max()),native_keypoint_reconstruction_max_mm=float(keyerror),
        raw_slot0_selected_max_rad=float(np.abs(raw-selected).max()),projection_replay_max_rad=float(np.abs(expected-projected).max()),
        requested_projected_max_rad=float(np.abs(projected-data['position_requested_rad']).max()),
        applied_actuator_max_rad=float(np.abs(data['position_applied_rad'][:,None]-data['actuator_substep_target_rad']).max()),
        expert_delayed_map_replay_max_rad=expert_map_error,clock_max_error_s=float(np.abs(obs['time_s']-data['time_before_s']).max()),
        raw_previous1_cosine_median=float(np.median(np.sum((raw-q)*(previous1-q),-1)/(np.linalg.norm(raw-q,axis=-1)*np.linalg.norm(previous1-q,axis=-1)+1e-20))),
        assumption='Intent only: hold measured palm-object transform fixed within tick; FK uses each absolute block target restored at its own query anchor. Actual next relative transform measured independently.',
        palm_link='iiwa14_link_7',hole_axis='hole local -Z; peg tip local -X (canonical insertion quaternion maps +X to +holeZ); signed axial down=-hole_z',joint_order=meta['joint_order'])
    atomic_json(destination/'summary.json',report)
    return report


def report(root):
    """Refresh bounded diagnostic numeric reports through tools.vitacformer report."""
    from .vitac_report import collect
    root=Path(root);registration=json.loads((root/'study_registration.json').read_text())
    if registration['model_updates']!=0 or registration['max_candidate_patches']!=1:
        raise ValueError('Explicit frozen-weight diagnostic study required')
    rows=[]
    for cohort in ('development','rescue/development'):
        for p in sorted((root/cohort).glob('family*_attempt*/*/result.json')):
            result=json.loads(p.read_text())
            if result.get('legal') and result.get('software_complete'):
                rows.append(audit(p.parent,root/'analysis'/p.parent.name))
    atomic_json(root/'analysis/summary.json',dict(episodes=rows,model_updates=0,
        index='0-based control actions; before at t/60, after at(t+1)/60',
        held12_is_not_rigid_grasp=True))
    collect(root,'development',roles=['V'])
    collect(root/'rescue','development',roles=['R'])
    return rows
