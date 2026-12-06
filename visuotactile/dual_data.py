"""Shared, allowlisted Tight-Insertion raw data boundary. No student weights.

All paths resolve from the project root. RGB-D stays in the original HDF5;
labels and segment masks are immutable acquisition provenance, not features.
"""
from pathlib import Path
import hashlib
import json
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'tight_raw_sensor_history_v1'
CURRENT = 'data/current/manifest.json'
ORIGINAL = 'outputs/visuotactile/run/ab_next_stage_20261203_01/sensor_takeover01_attempt01/learning_data_attempt01/B/state_data'
FINGERS = ['left_index_DP', 'left_middle_DP', 'left_ring_DP', 'left_thumb_DP', 'left_pinky_DP']


_relocations = (None, {})


def path(value):
    """Root-relative files plus byte-preserving historical provenance relocation."""
    global _relocations
    p=Path(value);p=p if p.is_absolute() else ROOT/p
    if p.exists():return p
    catalog=ROOT/'data/retained_catalog.json'
    if not catalog.exists():return p
    stamp=catalog.stat().st_mtime_ns
    if _relocations[0]!=stamp:
        data=json.loads(catalog.read_text());_relocations=(stamp,data)
    data=_relocations[1];origin=Path(data.get('origin_root',str(ROOT)))
    if p.is_relative_to(ROOT):relative=str(p.relative_to(ROOT))
    elif p.is_relative_to(origin):relative=str(p.relative_to(origin))
    else:return p
    return ROOT/data['aliases'].get(relative,relative)


def sha256(value):
    h = hashlib.sha256()
    with path(value).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(destination, value):
    p = path(destination); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(p)


def import_current(source=ORIGINAL, destination=CURRENT):
    """Preserve exact masks/segments; labels are later checked against raw PD targets."""
    source = path(source)
    old = json.loads(path(source / 'data.json').read_text())
    numeric = torch.load(path(source / 'numeric.pt'), weights_only=False, map_location='cpu')
    if numeric['data_sha256'] != sha256(source / 'data.json'):
        raise ValueError('Source numeric identity mismatch')
    entries = {}
    for identity in old['splits']['train'] + old['splits']['validation']:
        e = dict(old['entries'][identity]); r = numeric['records'][identity]
        p = path(e['path']).resolve()
        if not p.is_relative_to(ROOT):
            raise ValueError('Unexpected external training source')
        e['path'] = str(p.relative_to(ROOT))
        e['supervision_mask'] = r['supervision_mask'].tolist()
        e['control_segment'] = r['control_segment'].tolist()
        entries[identity] = e
    result = dict(version=VERSION, source_manifest_sha256=sha256(source/'data.json'),
                  source_numeric_sha256=sha256(source/'numeric.pt'),
                  splits={s:old['splits'][s] for s in ('train','validation')}, entries=entries,
                  action='transition/target_after_rad; postprocessing and queue already resolved',
                  force='latest valid obs/contact_substeps_local_N at or before obs/time_s',
                  finger_order=FINGERS, physics_hz=120, control_hz=60)
    # Keep the original 178-dimensional backend observations as training input.
    # They are small numerical acquisition history, not a learned visual cache.
    out = path(destination).parent; out.mkdir(parents=True, exist_ok=True)
    numerical = {i:{k:r[k] for k in ('robot','command','q_reached','u_expert','time','joint_limits','supervision_mask','control_segment')}
                 for i,r in numeric['records'].items() if i in entries}
    target = out/'observations.pt'
    torch.save(numerical, target)
    result['observations'] = str(target.relative_to(ROOT))
    result['observations_sha256'] = sha256(target)
    atomic_json(destination, result)
    return result


class Pool:
    def __init__(self, manifest=CURRENT, *, verify_numeric=True):
        self.manifest_path = path(manifest)
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest['version'] != VERSION:
            raise ValueError('Unknown raw data contract')
        if verify_numeric and sha256(self.manifest['observations']) != self.manifest['observations_sha256']:
            raise ValueError('Observation hash mismatch')
        self.records = torch.load(path(self.manifest['observations']), weights_only=False, map_location='cpu')
        tr = set(self.manifest['splits']['train']); va = set(self.manifest['splits']['validation'])
        if tr & va:
            raise ValueError('Trajectory split leakage')
        fam = lambda ids:{self.manifest['entries'][i]['family'] for i in ids}
        if fam(tr) & fam(va):
            raise ValueError('Family split leakage')

    def ids(self, split):
        return self.manifest['splits'][split]

    def trajectory(self, identity):
        return Trajectory(identity, self.manifest['entries'][identity], self.records[identity])


def measured_q(packet):
    """Canonical encoders from the latest arrived physical substep, including reset.

    Contact validity describes force acquisition, not joint encoder availability.
    Re-decoding normalized proprio would add a second, lossy float32 round trip.
    """
    q=packet['finger_joint_position_rad']; stamps=packet['contact_time_s']
    arrived=torch.isfinite(stamps)&(stamps<=packet['time_s'][...,None]+1e-6)
    if not arrived.any(-1).all():raise ValueError('No arrived measured joint encoder sample')
    idx=torch.where(arrived,stamps,torch.full_like(stamps,-torch.inf)).argmax(-1)
    selected=q.gather(-2,idx[...,None,None].expand(*idx.shape,1,29)).squeeze(-2)
    if not torch.isfinite(selected).all():raise ValueError('Nonfinite measured joint encoder')
    return selected


def latest_force(local, stamps, valid, observed):
    """Last available substep, never a future sample; per-axis missingness retained."""
    local = torch.as_tensor(local).float(); stamps = torch.as_tensor(stamps)
    observed = torch.as_tensor(observed); valid = torch.as_tensor(valid).bool()
    finite = torch.isfinite(local).flatten(-2)
    eligible = (stamps <= observed[...,None] + 1e-6) & torch.isfinite(stamps) & valid[...,None]
    ranking = torch.where(eligible, stamps, torch.full_like(stamps, -torch.inf))
    index = ranking.argmax(-1)
    row = torch.arange(len(local)); selected = local.flatten(-2)[row,index]
    mask = finite[row,index] & eligible[row,index,None]
    return torch.where(mask, selected, 0.), mask


class Trajectory:
    def __init__(self, identity, entry, record):
        self.identity, self.entry, self.record = identity, entry, record
        self.source = path(entry['path'])
        with h5py.File(self.source,'r') as f:
            e = f['episodes'][entry['episode']]
            meta = json.loads(f.attrs['metadata_json'])
            if meta['contact_bodies'] != FINGERS:
                raise ValueError('Finger order changed')
            get = lambda k:torch.from_numpy(e[k][:])
            time = get('obs/time_s'); q = measured_q(dict(finger_joint_position_rad=get('obs/finger_joint_position_rad'),contact_time_s=get('obs/contact_time_s'),time_s=time))
            if not torch.equal(q,record['robot'][:,:29]):raise ValueError('Raw encoder and preserved q disagree')
            previous = get('obs/actuator_target_rad').float()
            u = get('transition/target_after_rad').float()
            force, fv = latest_force(get('obs/contact_substeps_local_N'), get('obs/contact_time_s'),
                                     get('obs/contact_valid'), time)
            mask = torch.tensor(entry['supervision_mask'],dtype=torch.bool)
            segment = torch.tensor(entry['control_segment'],dtype=torch.long)
            if len(time) != len(mask) or not torch.equal(mask,record['supervision_mask']):
                raise ValueError('Mask/length mismatch')
            if not torch.equal(u[mask],record['u_expert'][mask]):
                raise ValueError('Supervised command is not actual PD target')
            if not torch.equal(previous,record['robot'][:,58:87]):
                raise ValueError('Previous applied target mismatch')
            if not torch.allclose(time, record['time'],atol=1e-6,rtol=0):
                raise ValueError('Observation timing mismatch')
            if (time[1:]<=time[:-1]).any():
                raise ValueError('Nonmonotonic observation clock')
            self.data = dict(q=q, qdot=record['robot'][:,29:58],previous_target=previous,u=u,
                force=force,force_valid=fv,time=time,robot=record['robot'],
                q_reached=record['q_reached'],limits=record['joint_limits'],
                camera_time=get('obs/camera_time_s'), camera_valid=get('obs/camera_valid').bool(),
                supervision_mask=mask,control_segment=segment)
            self.metadata = meta
            self.data['tactile'] = dict(force_w_N=get('obs/contact_substeps_w_N').reshape(-1,5,3),
                force_local_N=get('obs/contact_substeps_local_N').reshape(-1,5,3),
                position_base_m=get('obs/finger_position_base_m').reshape(-1,5,3),
                rotation_base=get('obs/finger_rotation_base').reshape(-1,5,3,3),
                time_s=get('obs/contact_time_s').flatten())
            self.data['tactile_valid']=get('obs/contact_valid').bool().repeat_interleave(2)
        if (self.data['camera_time']>time[:,None]+1e-6).any():
            raise ValueError('Future camera input')
        self.data['identity'] = identity

    def __len__(self):
        return len(self.data['time'])

    def rgb(self,ticks):
        """RGB-only read avoids decompressing unused depth for the FP branch."""
        ticks=[int(t) for t in ticks]
        if any(t<0 or t>=len(self) for t in ticks):raise IndexError('Invalid real RGB tick')
        if hasattr(self,'rgb_memmap'):
            return torch.from_numpy(np.asarray(self.rgb_memmap[ticks]).copy())
        with h5py.File(self.source,'r') as f:
            frames=f['episodes'][self.entry['episode']]['frames/rgb_u8']
            return torch.stack([torch.from_numpy(frames[t]) for t in ticks])

    def frame(self, tick):
        if not 0<=tick<len(self):
            raise IndexError('No negative wrap or invented future frame')
        with h5py.File(self.source,'r') as f:
            e=f['episodes'][self.entry['episode']]
            return dict(rgb=torch.from_numpy(e['frames/rgb_u8'][tick]),
                        depth=torch.from_numpy(e['frames/depth_m'][tick]),
                        depth_valid=torch.from_numpy(e['frames/depth_valid'][tick]),
                        time=self.data['camera_time'][tick],valid=self.data['camera_valid'][tick])


def supervision_audit(pool, *, hash_sources=False):
    result={'splits':{},'samples':[],'max_command_error_rad':0.,'max_projection_error_rad':0.,'max_pd_substep_error_rad':0.}
    from .position_control import project_processed_position_targets, REACHABLE_POSITION_EXECUTION
    seen={}; examples=set()
    for split in ('train','validation'):
        row=dict(histories=0,history_ticks=0,supervised_ticks=0,from_tick_zero=0,families=len({pool.manifest['entries'][i]['family'] for i in pool.ids(split)}))
        for identity in pool.ids(split):
            trajectory=pool.trajectory(identity); d=trajectory.data; e=trajectory.entry
            if hash_sources and sha256(trajectory.source)!=e['source_sha256']:
                raise ValueError('Raw source hash mismatch: '+identity)
            with h5py.File(trajectory.source,'r') as stream:
                ep=stream['episodes'][e['episode']]
                sub=torch.from_numpy(ep['transition/actuator_substep_target_rad'][:])
                result['max_pd_substep_error_rad']=max(result['max_pd_substep_error_rad'],float((sub-d['u'][:,None]).abs().max()))
            key=(e['source_sha256'],e['episode'])
            if key in seen:raise ValueError('Duplicated source: '+identity+' / '+seen[key])
            seen[key]=identity
            m=d['supervision_mask']; legal=m.nonzero().flatten(); row['histories']+=1
            row['history_ticks']+=len(trajectory);row['supervised_ticks']+=int(m.sum());row['from_tick_zero']+=int(m[0])
            projected=project_processed_position_targets(d['u'],d['previous_target'],d['limits'],REACHABLE_POSITION_EXECUTION)
            result['max_projection_error_rad']=max(result['max_projection_error_rad'],float((projected[m]-d['u'][m]).abs().max()))
            kind='full' if m[0] else 'suffix'
            if split=='train' and kind not in examples:
                examples.add(kind);result['samples'].append(dict(identity=identity,path=e['path'],kind=kind,
                    input_ticks=[0,len(trajectory)-1],supervised_ticks=[int(legal[0]),int(legal[-1])],
                    masked_ticks=int((~m).sum()),segments=[(int(v),int((d['control_segment']==v).sum())) for v in d['control_segment'].unique()],
                    F_t= d['force'][int(legal[0])].tolist(),joint_order=trajectory.metadata['joint_order']))
        row['suffix_histories']=row['histories']-row['from_tick_zero'];result['splits'][split]=row
    return result
