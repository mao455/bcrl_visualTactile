"""Sensor-only 140-D Play actor construction; no simulator object access.

Static calibration/CAD and an explicit sensor packet are the complete API.
Truth may be supplied by a diagnostic caller, never by the deployed estimator.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .kinematics import EncoderKinematics

FIELDS = [('joint_pos',29),('joint_vel',29),('prev_action_targets',29),('palm_pos',3),
          ('palm_rot',4),('object_rot',4),('fingertip_pos_rel_palm',15),
          ('keypoints_rel_palm',12),('keypoints_rel_goal',12),('object_scales',3)]
CORNERS = np.array([(1,1,1),(1,1,-1),(-1,-1,1),(-1,-1,-1)],dtype=np.float32)


def rotation(q):
    return Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()


def pose_matrix(p):
    t=np.eye(4);t[:3,:3]=rotation(p[3:]);t[:3,3]=p[:3];return t


def matrix_pose(t):
    q=Rotation.from_matrix(t[:3,:3]).as_quat(canonical=True)
    return np.r_[t[:3,3],q[[3,0,1,2]]]


class ActorBridge:
    def __init__(self, calibration):
        self.c=calibration
        self.limits=np.asarray(calibration['joint_limits_rad'],dtype=np.float32)
        self.base=pose_matrix(np.r_[calibration['base_position_env'],calibration['base_orientation_wxyz']])
        self.fk=EncoderKinematics(calibration['robot_urdf'],calibration['joint_order'],
                                 ['iiwa14_link_7',*calibration['fingertip_links']])
        self.scale=np.asarray(calibration['object_scale'],dtype=np.float32)
        self.offsets=CORNERS*self.scale*calibration['object_base_size']*calibration['keypoint_scale']*.5
        self.reward_offsets=(CORNERS*np.asarray(calibration['fixed_size'])*calibration['keypoint_scale']*.5
                             if calibration['fixed_size_keypoint_reward'] else self.offsets)
        self.reset()

    def reset(self):
        self.stage=0;self.near_count=0;self.last_tick=None

    def robot_geometry(self, proprio):
        prop=np.asarray(proprio,dtype=np.float32)
        q=(prop[:29]+1)*.5*(self.limits[:,1]-self.limits[:,0])+self.limits[:,0]
        p,r=self.fk(torch.from_numpy(q[None]))
        p=p[0].numpy()@self.base[:3,:3].T+self.base[:3,3]
        r=self.base[:3,:3]@r[0].numpy()
        wrist=np.eye(4);wrist[:3,:3]=r[0];wrist[:3,3]=p[0]
        palm=p[0]+r[0]@np.array([0.,-.02,.16])
        ft=p[1:]+(r[1:]@np.array([.02,.002,0.]))
        quat=Rotation.from_matrix(r[0]).as_quat(canonical=True)
        return dict(q=q,wrist=wrist,palm=palm,palm_xyzw=quat,fingertips=ft)

    def camera_poses(self, geometry):
        wrist_mount=pose_matrix(np.r_[self.c['wrist']['pos_parent_m'],self.c['wrist']['quat_parent_ros_wxyz']])
        return [pose_matrix(p) for p in self.c['fixed_camera_poses']]+[geometry['wrist']@wrist_mount]

    def goal(self,hole):
        rel=self.c['insert_poses_xyzw'][min(self.stage,len(self.c['insert_poses_xyzw'])-1)]
        transform=pose_matrix(hole)@pose_matrix(np.r_[rel[:3],rel[6],rel[3:6]])
        return matrix_pose(transform)

    def keypoints(self,pose,reward=False):
        return np.asarray(pose[:3])+(self.reward_offsets if reward else self.offsets)@rotation(pose[3:]).T

    def advance(self,obj,hole,tick):
        # Called once per actual post-step exposure; native score remains separate.
        if self.last_tick is None:
            self.last_tick=tick;return
        if tick<=self.last_tick:raise ValueError('Noncausal stage update')
        self.last_tick=tick
        distance=np.linalg.norm(self.keypoints(obj,True)-self.keypoints(self.goal(hole),True),axis=1).max()
        if distance<=self.c['insertion_tolerance_m']:
            self.near_count+=1
        elif self.c['force_consecutive_near_goal_steps']:
            self.near_count=0
        if self.near_count>=self.c['success_steps'] and self.stage<len(self.c['insert_poses_xyzw']):
            self.stage+=1;self.near_count=0

    def build(self,proprio,target,obj,goal,geometry=None):
        g=self.robot_geometry(proprio) if geometry is None else geometry
        oq=np.asarray(obj[3:]);oq=oq/np.linalg.norm(oq)
        # wxyz geometry; actor's legacy convention is xyzw.
        fields=[proprio[:29],proprio[29:58],target,g['palm'],g['palm_xyzw'],oq[[1,2,3,0]],
                (g['fingertips']-g['palm']).reshape(-1),
                (self.keypoints(obj)-g['palm']).reshape(-1),
                (self.keypoints(obj)-self.keypoints(goal)).reshape(-1),self.scale]
        value=np.concatenate(fields).astype(np.float32)
        if value.shape!=(140,) or not np.isfinite(value).all():raise ValueError('Invalid sensor actor')
        return np.clip(value,-self.c['clip_obs'],self.c['clip_obs'])
