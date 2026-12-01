"""Causal RGB-D projection and palm crop; no scene/object/goal state accepted."""
import torch


def quaternion_matrix(q):
    q = q/q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1], 3, 3)


def select_points(points, count):
    """Fixed raster-rank selection; duplicates only explicit short-cloud padding."""
    n = len(points)
    if n == 0:
        return points.new_zeros(count, points.shape[-1]), torch.zeros(count, dtype=torch.bool, device=points.device)
    indices = torch.arange(count, device=points.device)*n//count if n >= count else torch.arange(count, device=points.device)%n
    valid = torch.ones(count, dtype=torch.bool, device=points.device)
    if n < count:
        valid[n:] = False
    return points[indices], valid


@torch.no_grad()
def project_frame(rgb, depth, depth_valid, camera_pose_w, intrinsics, base_pose_w,
                  palm_position_base, palm_rotation_base, camera_time, time, *, count=1000):
    if (rgb.shape != (3, 3, 252, 448) or depth.shape != (3, 1, 252, 448)
            or depth_valid.shape != depth.shape or camera_pose_w.shape != (3, 7)
            or intrinsics.shape != (3, 3, 3) or base_pose_w.shape != (7,)):
        raise ValueError('Full calibrated native three-camera frame required')
    if (camera_time > time+1e-6).any() or not torch.isfinite(camera_pose_w).all():
        raise ValueError('Future exposure or invalid active camera pose')
    # Isaac distance_to_image_plane is optical Z, not radial range. ROS camera:
    # +X right, +Y down, +Z forward; pixel centers use the saved K convention.
    yy, xx = torch.meshgrid(torch.arange(252, device=depth.device), torch.arange(448, device=depth.device), indexing='ij')
    rays = torch.stack((xx, yy, torch.ones_like(xx)), -1).float()
    camera_xyz = torch.einsum('cij,hwj->chwi', torch.linalg.inv(intrinsics), rays)*depth[:, 0, ..., None]
    world_xyz = torch.einsum('cij,chwj->chwi', quaternion_matrix(camera_pose_w[:, 3:]), camera_xyz)+camera_pose_w[:, None, None, :3]
    base_rotation = quaternion_matrix(base_pose_w[3:])
    xyz = torch.einsum('ji,chwj->chwi', base_rotation, world_xyz-base_pose_w[:3])
    color = rgb.permute(0, 2, 3, 1).float()/(255. if rgb.dtype == torch.uint8 else 1.)
    valid = depth_valid[:, 0].bool() & torch.isfinite(depth[:, 0]) & (depth[:, 0] > 0)
    all_points = torch.cat((xyz, color), -1)[valid]
    global_points, global_valid = select_points(all_points, count)
    palm_xyz = (all_points[:, :3]-palm_position_base)@palm_rotation_base
    # Observable hand-base crop in meters, broad enough for native hand/held
    # objects. It is identical for zero, nonzero and unavailable force values.
    lo = palm_xyz.new_tensor([-.20, -.20, -.12])
    hi = palm_xyz.new_tensor([.30, .20, .30])
    inside = ((palm_xyz >= lo) & (palm_xyz <= hi)).all(-1)
    local_points, local_valid = select_points(all_points[inside, :3], count)
    return dict(global_points=global_points, global_valid=global_valid,
                local_points=local_points, local_valid=local_valid,
                full_valid_count=int(valid.sum()), local_valid_count=int(inside.sum()))
