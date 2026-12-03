"""C in the actual GPU batch executor, preserving B's command/queue code."""
import torch

from .gpu_batch_controller import GPUBatchedResidualController
from .kinematics import EncoderKinematics
from .transdex_geometry import project_frame


class CController(GPUBatchedResidualController):
    policy_kind = 'transdex_C'

    def __init__(self, saved, metadata, dino, count, **kwargs):
        super().__init__(saved, metadata, dino, count, **kwargs)
        if saved['contract'].get('perception_encoder') != 'transdex_C_perception_v1' or not self.neural_batch:
            raise ValueError('Explicit C weights and native neural batch execution required')
        self.metadata = metadata
        self.fk = EncoderKinematics(metadata['config']['assets']['robot_urdf'], metadata['joint_order'], links=('iiwa14_link_7',))
        if self.fk.sha256 != metadata['fk_urdf_sha256']:
            raise ValueError('C online crop FK asset changed')
        self.point_calls = 0

    @torch.no_grad()
    def point_features(self, packet, ids, q):
        m = self.metadata
        palms, rotations = self.fk(q)
        global_points, local_points = [], []
        for row, lane in enumerate(ids):
            intrinsics = torch.tensor([c['intrinsics'][lane] for c in m['cameras']], device=self.device)
            origin = torch.tensor(m['env_origins_w'][lane], device=self.device)
            base = torch.cat((torch.tensor(m['base_position_env'], device=self.device)+origin,
                              torch.tensor(m['base_orientation_wxyz'], device=self.device)))
            cloud = project_frame(packet['image'][lane, :, :3].to(self.device), packet['depth_m'][lane].to(self.device),
                packet['depth_valid'][lane].to(self.device), packet['camera_pose_w'][lane].to(self.device),
                intrinsics, base, palms[row, 0], rotations[row, 0], packet['camera_time_s'][lane].to(self.device),
                packet['time_s'][lane].to(self.device))
            global_points.append(torch.cat((cloud['global_points'], cloud['global_valid'][:, None]), -1))
            local_points.append(torch.cat((cloud['local_points'], cloud['local_valid'][:, None]), -1))
        vision = self.lanes[0].model.vision
        spatial = vision.spatial_batch(torch.stack(global_points), torch.stack(local_points))
        tokens = vision.projection(spatial)+vision.branch.weight
        summary = vision.read_batch(tokens, packet['time_s'][ids, None].to(self.device)-packet['camera_time_s'][ids].to(self.device),
                                    packet['camera_valid'][ids].to(self.device))
        self.point_calls += 1
        return tokens, summary, spatial

    @torch.no_grad()
    def act(self, packet, diagnostics, active, **kwargs):
        if kwargs.get('current_features') is not None:
            raise ValueError('C cannot consume DINO cache in the formal executor')
        ids = [i for i, flag in enumerate(active) if flag]
        commands = packet['actuator_target_rad'].clone()
        if ids:
            self._act_neural_batch(packet, diagnostics, ids, commands)
            for lane in ids:
                self.visual_frames[lane] += 1
        return commands

    def vision_execution_report(self):
        return dict(version='transdex_C_native_point_execution_v1', real_lanes=sum(self.visual_frames),
            point_forward_calls=self.point_calls, consumed_observations_per_lane=list(self.visual_frames),
            dino_forward_calls=0, force_used_in_point_selection=False, control_hz=60)
