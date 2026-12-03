"""Isolated C source registration, raw-sensor preparation and existing stages."""
import argparse
import json
from pathlib import Path
import time

import h5py
import torch

from visuotactile.compact import sha256
from visuotactile.checkpointing import save
from visuotactile.training_resources import atomic_json

PROJECT = Path(__file__).resolve().parents[1]
CANONICAL = Path('/home/CNS2025331827/docs/bc+rl_RSS')
RUN = CANONICAL/'outputs/visuotactile/run/transdex_C_20261201_01'
BASE = CANONICAL/'outputs/visuotactile/run/tight_full_curve_20261127_01'


def read(path):
    return json.loads(Path(path).read_text())


def prepare_points(root):
    from visuotactile.kinematics import EncoderKinematics
    from visuotactile.transdex_geometry import project_frame
    source = BASE/'plus_corrected24/B/state_data'
    data = read(source/'data.json')
    numeric = torch.load(source/'numeric.pt', map_location='cpu', weights_only=False)['records']
    dest = root/'C/state_data'
    (dest/'perception').mkdir(parents=True, exist_ok=True)
    if not (dest/'data.json').exists():
        (dest/'data.json').write_bytes((source/'data.json').read_bytes())
        for name in ('statistics.pt', 'numeric.pt'):
            (dest/name).symlink_to(source/name)
    else:
        assert sha256(dest/'data.json') == sha256(source/'data.json')
    index_path = root/'C/cache_index.json'
    index = read(index_path) if index_path.exists() else dict(version='transdex_C_raw_points_v1',
        complete=False, data_sha256=sha256(source/'data.json'), entries={})
    began = time.time()
    for identity in data['splits']['train']+data['splits']['validation']:
        entry = data['entries'][identity]
        out = dest/'perception'/(identity+'.pt')
        if identity in index['entries']:
            assert sha256(out) == index['entries'][identity]['sha256']
            continue
        if out.exists():
            raise FileExistsError('Unregistered point shard; preserve and inspect '+str(out))
        actual_sha = sha256(entry['path'])
        if actual_sha != entry['source_sha256']:
            raise ValueError('Raw trajectory SHA mismatch: '+identity)
        with h5py.File(entry['path'], 'r') as stream:
            meta = json.loads(stream.attrs['metadata_json'])
            group = stream['episodes/'+entry['episode']]
            fk = EncoderKinematics(meta['config']['assets']['robot_urdf'], meta['joint_order'], links=('iiwa14_link_7',))
            assert fk.sha256 == meta['fk_urdf_sha256']
            q = numeric[identity]['robot'][:, :29].cuda()
            palm, rotation = fk(q)
            intrinsics = torch.tensor([c['intrinsics'][0] for c in meta['cameras']], device='cuda')
            origin = torch.tensor(meta['env_origins_w'][0], device='cuda')
            base = torch.cat((torch.tensor(meta['base_position_env'], device='cuda')+origin,
                              torch.tensor(meta['base_orientation_wxyz'], device='cuda')))
            times = torch.from_numpy(group['obs/time_s'][:])
            ct = torch.from_numpy(group['obs/camera_time_s'][:])
            cv = torch.from_numpy(group['obs/camera_valid'][:]).bool()
            patches, local, counts = [], [], []
            for lo in range(0, len(times), 8):
                hi = min(lo+8, len(times))
                rgb = torch.from_numpy(group['frames/rgb_u8'][lo:hi]).cuda()
                depth = torch.from_numpy(group['frames/depth_m'][lo:hi]).cuda()
                valid = torch.from_numpy(group['frames/depth_valid'][lo:hi]).cuda()
                poses = torch.from_numpy(group['obs/camera_pose_w'][lo:hi]).cuda()
                for j in range(hi-lo):
                    t = lo+j
                    cloud = project_frame(rgb[j], depth[j], valid[j], poses[j], intrinsics, base,
                        palm[t, 0], rotation[t, 0], ct[t].cuda(), times[t].cuda())
                    patches.append(torch.cat((cloud['global_points'], cloud['global_valid'][:, None]), -1).cpu())
                    local.append(torch.cat((cloud['local_points'], cloud['local_valid'][:, None]), -1).cpu())
                    counts.append([cloud['full_valid_count'], cloud['local_valid_count']])
            touch = {target:torch.from_numpy(group['obs/'+source_name][:]).flatten(0, 1)
                for source_name,target in (
                    ('contact_substeps_w_N','force_w_N'), ('contact_substeps_local_N','force_local_N'),
                    ('finger_position_base_m','position_base_m'), ('finger_rotation_base','rotation_base'),
                    ('contact_time_s','time_s'))}
            touch_valid = torch.from_numpy(group['obs/contact_valid'][:]).bool().repeat_interleave(2)
        shard = dict(patches=torch.stack(patches), depth=torch.stack(local), camera_time=ct, camera_valid=cv,
            tactile=touch, tactile_valid=touch_valid, point_counts=torch.tensor(counts),
            source_sha256=actual_sha, version='transdex_C_raw_points_v1')
        save(out, shard)
        index['entries'][identity] = dict(path=str(out), sha256=sha256(out), source_sha256=actual_sha,
            frames=len(times), full_min=min(v[0] for v in counts), local_min=min(v[1] for v in counts))
        atomic_json(index_path, index)
        atomic_json(root/'point_progress.json', dict(completed=len(index['entries']), total=262,
            identity=identity, elapsed_s=time.time()-began, utc=time.time()))
        print(json.dumps(dict(completed=len(index['entries']), identity=identity, seconds=round(time.time()-began, 2))), flush=True)
    index['complete'] = True
    atomic_json(index_path, index)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['points', 'frontend', 'finalize-backend'])
    p.add_argument('--root', type=Path, default=RUN)
    a = p.parse_args()
    if a.stage == 'points':
        prepare_points(a.root)
    elif a.stage == 'frontend':
        from tools.tight_fresh_train import train
        from visuotactile.trajectory_training import profile
        if not read(a.root/'gate.json')['passed']:
            raise ValueError('C transport/gradient acceptance is required before formal training')
        train(a.root, 'B', 60, offline_anchor_batch=64, trajectory_batch_profile=profile())
        finalize(a.root/'C/training', 12360, frontend=True)
    elif a.stage == 'finalize-backend':
        finalize(a.root/'C/backend/B/training', 48720, frontend=False)


def finalize(directory, updates, *, frontend):
    saved = torch.load(directory/'last.pt', map_location='cpu', weights_only=False)
    if saved['updates'] != updates or saved['epoch'] != 60:
        raise ValueError('C terminal budget is incomplete')
    if saved.get('disposable', False):
        raise ValueError('Debug parameters cannot become C terminal weights')
    old = directory/'best.pt'
    if old.exists():
        old.rename(directory/'validation_selected_not_deployed.pt')
    from visuotactile.checkpointing import promote_snapshot
    promote_snapshot(directory/'last.pt', old)
    model_sha = sha256(old)
    atomic_json(directory/'fixed_epoch60_selection.json', dict(epoch=60, updates=updates,
        checkpoint=str(old.resolve()), sha256=model_sha, selection='preregistered final epoch60',
        validation_selected_deployed=False, frontend=frontend, utc=time.time()))


if __name__ == '__main__':
    main()
