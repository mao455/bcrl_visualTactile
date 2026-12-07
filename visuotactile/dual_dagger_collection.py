"""One deferred, sensor-teacher DAgger round for the two complete dual policies.

Only a verified completion/selection gate may enable physical collection. Raw
histories include the whole student prefix; supervision admits clean, actually
executed expert suffixes only. This module never changes the original pool.
"""
import copy
import fcntl
import hashlib
import json
import os
import re
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from .dual_data import ROOT, VERSION as DATA_VERSION, Pool, path, sha256, atomic_json, measured_q, FINGERS

VERSION = 'tight_matched_ab_dagger_collection_round1_v2'
GATE_VERSION = 'tight_matched_ab_dagger_ready_v2'
METHODS = ('visual_history_a', 'visual_history_b')
NEVER = 10**9
TRANSFER_MASK_TICKS = 2


def read(value):
    return json.loads(path(value).read_text())


def relative(value):
    p = path(value).resolve()
    if not p.is_relative_to(ROOT.resolve()):
        raise ValueError('DAgger output must remain inside this project')
    return str(p.relative_to(ROOT.resolve()))


def owned_directory(value, kind):
    p = path(value)
    if p.is_symlink() or not p.resolve().is_relative_to((ROOT/kind).resolve()) or p.resolve() == (ROOT/kind).resolve():
        raise ValueError('Explicit new project '+kind+' child required')
    # Reject parent symlinks too: no writes through retained/shared aliases.
    for parent in (p, *p.parents):
        if parent == ROOT.parent:
            break
        if parent.is_symlink():
            raise ValueError('DAgger outputs must not traverse symlinks')
    return p


def research_configuration(value='configs/matched_ab_research.json'):
    research = read(value)
    if (research.get('dagger_rounds') != 1 or research.get('base_epochs') != 60
            or research.get('backend_epochs') != 60
            or research.get('selection_epochs') != [10, 30, 60]
            or len(research.get('development_seeds', [])) < 32):
        raise ValueError('The predeclared matched A/B single-round program is required')
    if set(research['development_seeds']) & set(research['sealed_seeds']):
        raise ValueError('Sealed development overlap')
    return research


def selection_key(evaluation, epoch):
    """Same predeclared development-only ranking, with earlier age as final tie."""
    rows = [r for r in evaluation['episodes'] if r['cohort'] == 'development']
    fields = ('strict_success', 'native_cumulative10_first_subgoal',
              'first_native15mm_gate', 'held_near_hole60', 'held12')
    return tuple(sum(bool(r.get(k)) for r in rows if r.get('legal')) for k in fields) + (-int(epoch),)


def _checkpoint(value):
    # Metadata inspection need not materialize hundreds of MB of model tensors.
    return torch.load(path(value), map_location='cpu', weights_only=False, mmap=True)


def _verify_stage(method, row, epoch, research):
    ev = read(row['evaluation'])
    if (sha256(row['evaluation']) != row['evaluation_sha256']
            or ev.get('version') != 'tight_dual_complete_native_v1'
            or ev.get('software_complete') is not True
            or ev.get('complete_native_episodes') is not True
            or ev.get('method') != method or ev.get('frontend_only') is not False):
        raise ValueError('Complete matched native evaluation required: '+method)
    registration = ev.get('registration', {})
    expected = [(group, int(seed), int(seed)+100000)
                for group, seeds in [('train', research['train_seeds']),
                                     ('development', research['development_seeds'])]
                for seed in seeds]
    key = lambda r:(r['cohort'], int(r['seed']), int(r['event_seed']))
    if ([key(r) for r in registration.get('specifications', [])] != expected
            or sorted(key(r) for r in ev.get('episodes', [])) != sorted(expected)
            or any(r.get('software_complete') is not True for r in ev['episodes'])
            or registration.get('num_envs') != research['evaluation_lanes']):
        raise ValueError('All registered paired expanded states and fixed lane count required')
    for field in ('frontend', 'backend'):
        if sha256(row[field]) != row[field+'_sha256']:
            raise ValueError('Selected checkpoint hash mismatch')
        if registration.get(field+'_sha256') != row[field+'_sha256']:
            raise ValueError('Evaluation does not bind the matched '+field)
    configuration = read(row['config'])
    front = _checkpoint(row['frontend'])
    if (front.get('epoch') != 60 or front.get('identity', {}).get('config') != configuration
            or front.get('identity', {}).get('stage') != 'frontend'):
        raise ValueError('Selected final frontend60 configuration differs')
    rear = _checkpoint(row['backend'])
    if rear.get('identity', {}).get('config') != configuration or rear.get('identity', {}).get('stage') != 'backend':
        raise ValueError('Selected backend configuration differs')
    if (rear.get('epoch') != int(epoch)
            or rear.get('identity', {}).get('frontend_sha256') != row['frontend_sha256']):
        raise ValueError('Backend age or exact matching frontend differs')
    return ev


def verify_base_recovery(configuration):
    """Inspect actual final recovery states, rather than trusting progress JSON."""
    import math
    from .dual_training import identity
    pool = Pool(configuration['manifest'])
    count = len(pool.ids('train'))
    frontend = path(configuration['output'])/'frontend.pt'
    for stage, per_epoch in (('frontend', math.ceil(count/configuration['effective_batch'])),
                             ('backend', count)):
        recovery = _checkpoint(path(configuration['output'])/(stage+'.pt'))
        expected = identity(configuration, stage)
        if stage == 'backend': expected = dict(expected, frontend_sha256=sha256(frontend))
        if (recovery.get('identity') != expected or recovery.get('epoch') != 60
                or recovery.get('updates') != 60*per_epoch or recovery.get('position') != 0
                or recovery.get('deck') is not None):
            raise ValueError('Base final recovery identity/age differs: '+stage)
        if not recovery.get('optimizer', {}).get('state') or not recovery.get('rng'):
            raise ValueError('Base final optimizer/RNG recovery missing: '+stage)
        weights = 'ema' if stage == 'frontend' else 'model'
        milestone = _checkpoint(path(configuration['output'])/(stage+'_epoch_0060.pt'))
        if (milestone.get('identity') != expected or milestone.get('epoch') != 60
                or milestone.get('updates') != recovery['updates']
                or set(milestone[weights]) != set(recovery[weights])
                or any(not torch.equal(v, milestone[weights][k]) or not torch.isfinite(v).all()
                       for k,v in recovery[weights].items())):
            raise ValueError('Base final weights and durable recovery differ: '+stage)


def verify_completion_gate(gate_path):
    """Require both base programs AND all common full native selection stages.

    No FP receipt or FP checkpoint can satisfy this v2 gate. Each stage row
    binds config, frontend/backend/evaluation paths and SHA256 values. The
    selected row must equal the best of exactly epochs 10/30/60 under the
    predeclared development-only rule; final epoch60 remains preserved.
    """
    gate = read(gate_path)
    if (gate.get('version') != GATE_VERSION or gate.get('round_index') != 1
            or set(gate.get('methods', {})) != set(METHODS)):
        raise ValueError('Both matched A/B base programs and exactly one round required')
    research_path = gate.get('research', 'configs/matched_ab_research.json')
    research = research_configuration(research_path)
    if gate.get('research_sha256') != sha256(research_path):
        raise ValueError('Predeclared research configuration changed')
    pool = Pool(gate.get('original_manifest', 'data/current/manifest.json'))
    if gate.get('original_manifest_sha256') != sha256(pool.manifest_path):
        raise ValueError('Original pool identity changed')
    for method, row in gate['methods'].items():
        c = read(row['config'])
        if (c['method'] != method or not c.get('formal') or c['epochs'] != 60
                or c['backend_epochs'] != 60):
            raise ValueError('Original matched frontend60/backend60 program required: '+method)
        for name in ('progress.json', 'backend_progress.json'):
            progress = read(path(c['output'])/name)
            if progress.get('remaining_updates') != 0 or progress.get('epoch', -1)+1 < 60:
                raise ValueError('Original base training remains unfinished: '+method+'/'+name)
        verify_base_recovery(c)
        if sha256(c['manifest']) != gate['original_manifest_sha256']:
            raise ValueError('Original pool differs from selected base program')
        if row.get('selection_rule') != research['selection_rule']:
            raise ValueError('Identical predeclared A/B selection rule required')
        stages = row.get('stage_evaluations', {})
        if set(stages) != {str(e) for e in research['selection_epochs']}:
            raise ValueError('Every base backend10/30/60 expanded evaluation is required')
        evaluated = {}
        for epoch, stage in stages.items():
            if stage.get('config') != row['config']:
                raise ValueError('One base configuration per method required')
            evaluated[int(epoch)] = _verify_stage(method, stage, int(epoch), research)
        best = max(evaluated, key=lambda e:selection_key(evaluated[e], e))
        selected = stages[str(best)]
        if row.get('epoch') != best or any(row.get(k) != selected.get(k) for k in (
                'config', 'frontend', 'frontend_sha256', 'backend', 'backend_sha256',
                'evaluation', 'evaluation_sha256')):
            raise ValueError('Selected checkpoint is not the predeclared best matched policy')
    return gate, pool


def build_completion_gate(destination, method_stages, *,
                          research='configs/matched_ab_research.json',
                          original_manifest='data/current/manifest.json'):
    """Build the immutable selection gate from actual completed stage files.

    method_stages maps method -> epoch -> {config,frontend,backend,evaluation}.
    The owner must supply all predeclared stages; this helper never trains,
    evaluates, edits old results or invents a success receipt.
    """
    settings = research_configuration(research)
    if set(method_stages) != set(METHODS):
        raise ValueError('A and B are required')
    methods = {}
    for method, inputs in method_stages.items():
        stages = {}
        for epoch, inputs_row in inputs.items():
            row = {key:relative(inputs_row[key]) for key in ('config','frontend','backend','evaluation')}
            row.update({key+'_sha256':sha256(row[key]) for key in ('frontend','backend','evaluation')})
            stages[str(int(epoch))] = row
        if set(stages) != {str(e) for e in settings['selection_epochs']}:
            raise ValueError('Exactly the predeclared stage ages are required')
        best = max((int(e) for e in stages), key=lambda e:selection_key(read(stages[str(e)]['evaluation']), e))
        methods[method] = dict(stages[str(best)], epoch=best, stage_evaluations=stages,
                               selection_rule=settings['selection_rule'])
    gate = dict(version=GATE_VERSION, round_index=1, research=relative(research),
        research_sha256=sha256(research), original_manifest=relative(original_manifest),
        original_manifest_sha256=sha256(original_manifest), methods=methods)
    destination = owned_directory(destination, 'outputs')
    if destination.exists() and read(destination) != gate:
        raise ValueError('Never replace an existing different DAgger selection gate')
    if not destination.exists():
        atomic_json(destination, gate)
    verify_completion_gate(destination)
    return gate


def training_cases(pool, families):
    """Only old layout10 training families with known original reset seeds.

    The family is checked against actual train/validation membership. Restricting
    reset reconstruction to this existing layout avoids inventing initial states
    or confusing a takeover trajectory identity with an independent family.
    """
    if not families or len(set(families)) != len(families):
        raise ValueError('Unique, explicit existing training families required')
    train = {pool.manifest['entries'][i]['family'] for i in pool.ids('train')}
    validation = {pool.manifest['entries'][i]['family'] for i in pool.ids('validation')}
    research = research_configuration()
    prohibited = set(research['development_seeds']) | set(research['sealed_seeds'])
    cases = []
    for family in families:
        match = re.fullmatch(r'layout10_train_(\d+)', family)
        if family not in train or family in validation or match is None:
            raise ValueError('Only existing layout10 TRAIN families: '+family)
        seed = int(match.group(1))
        if seed in prohibited:
            raise ValueError('Development/sealed family cannot be collected')
        cases.append(dict(family=family, seed=seed, event_seed=seed+100000, split='train'))
    return cases


def prepare(gate_path, output, data_root, families):
    gate, pool = verify_completion_gate(gate_path)
    output = owned_directory(output, 'outputs'); data_root = owned_directory(data_root, 'data')
    cases = training_cases(pool, families)
    research = research_configuration()
    if families != research['dagger_training_families']:
        raise ValueError('Both methods must receive the same eight predeclared family opportunities')
    from .deviation_takeover import profile
    state = read('configs/tight_state.json')
    if sha256(state['expert_checkpoint']) != state['expert_sha256']:
        raise ValueError('Frozen sensor-teacher checkpoint changed')
    plan = dict(version=VERSION, round_index=1, gate=relative(gate_path), gate_sha256=sha256(gate_path),
        original_manifest=relative(pool.manifest_path), original_manifest_sha256=sha256(pool.manifest_path),
        data_root=relative(data_root), output=relative(output), methods=gate['methods'], cases=cases,
        trigger=profile('any'), fallback_tick=NEVER, transfer_mask_ticks=TRANSFER_MASK_TICKS,
        expert_checkpoint=relative(state['expert_checkpoint']), expert_sha256=state['expert_sha256'],
        physics_hz=120, control_hz=60, final_test_opened=False,
        admission='legal native-success capture with a nonempty clean actually-executed teacher suffix',
        source_sha256={name: sha256(name) for name in (
            'visuotactile/dual_dagger_collection.py', 'visuotactile/dual_deployment.py',
            'visuotactile/dual_data.py', 'visuotactile/position_control.py',
            'visuotactile/sensor_expert_bridge.py', 'visuotactile/sensor_reinitialization.py',
            'visuotactile/sensor_pose.py', 'visuotactile/recording.py',
            'visuotactile/takeover_trigger.py', 'visuotactile/deviation_takeover.py',
            'tools/tight_sensor_expert.py')})
    if (output/'plan.json').exists():
        if read(output/'plan.json') != plan:
            raise ValueError('Existing collection registration differs')
        return plan
    if output.exists() or data_root.exists():
        raise FileExistsError('Never adopt an unregistered existing collection/data directory')
    output.mkdir(parents=True); data_root.mkdir(parents=True)
    atomic_json(output/'plan.json', plan)
    return plan


def supervision_from_trace(source, valid, clean, source_step, queue_length, takeover, segment):
    """Mask student/transfer ticks even when a zero-delay bridge is clean early."""
    source = torch.as_tensor(source).long(); valid = torch.as_tensor(valid).bool()
    clean = torch.as_tensor(clean).bool(); segment = torch.as_tensor(segment).long()
    issued = torch.as_tensor(source_step).long(); queue = torch.as_tensor(queue_length).long()
    switch = torch.as_tensor(takeover).long(); n = len(source)
    if any(x.shape != (n,) for x in (valid, clean, segment, issued, queue, switch)) or n == 0:
        raise ValueError('Consecutive singleton trace arrays required')
    if ((source != 0) & (source != 1)).any() or (queue < 1).any() or (segment[1:] < segment[:-1]).any():
        raise ValueError('Invalid authority/queue/segment provenance')
    if (source[1:] < source[:-1]).any():
        raise ValueError('Only one irreversible student-to-expert switch is allowed')
    ticks = torch.arange(n)
    # Two explicit transfer ticks plus the original delay-queue flush.
    ready = ticks >= switch + torch.maximum(torch.full_like(queue, TRANSFER_MASK_TICKS), queue-1)
    mask = source.bool() & valid & clean & ready & (issued >= switch)
    if mask[0] or (valid & ~source.bool()).any() or (mask & (issued > ticks)).any():
        raise ValueError('Future/unexecuted expert suggestion cannot be a label')
    return mask, segment


def record_from_capture(source, episode):
    """Rebuild small robot178 observations from immutable physical recordings."""
    from .native_data import robot_rows
    with h5py.File(source, 'r') as f:
        e = f['episodes'][episode]; meta = json.loads(f.attrs['metadata_json'])
        if not bool(e.attrs.get('complete')) or meta['contact_bodies'] != FINGERS:
            raise ValueError('Incomplete capture or changed finger order')
        get = lambda name: torch.from_numpy(e[name][:])
        time_s = get('obs/time_s'); n = len(time_s)
        if not torch.equal(get('obs/step_id'), torch.arange(n)) or (time_s[1:] <= time_s[:-1]).any():
            raise ValueError('Capture must retain every student/expert tick from reset')
        if abs(meta['control_dt']-1/60.) > 1e-8 or abs(meta['physics_dt']-1/120.) > 1e-8:
            raise ValueError('Native physical/control clock changed')
        q = measured_q(dict(finger_joint_position_rad=get('obs/finger_joint_position_rad'),
            contact_time_s=get('obs/contact_time_s'), time_s=time_s))
        previous = get('obs/actuator_target_rad').float(); u = get('transition/target_after_rad').float()
        request = get('transition/position_requested_rad').float()
        sub = get('transition/actuator_substep_target_rad').float()
        applied = get('transition/position_applied_rad').float()
        if sub.shape != (n, 2, 29) or not torch.equal(sub, u[:, None].expand_as(sub)):
            raise ValueError('Actual PD targets differ across the two physical substeps')
        if not torch.equal(u, applied) or not torch.equal(u, request) or not torch.equal(previous[1:], u[:-1]):
            raise ValueError('Actual requested/applied/previous target chain differs')
        trace = lambda name: get('transition/dagger/'+name).reshape(n)
        mask, segment = supervision_from_trace(trace('control_source'), trace('expert_label_valid'),
            trace('switch_clean'), trace('expert_source_step'), trace('expert_queue_length'),
            trace('takeover_tick'), trace('segment_id'))
        mapped = get('transition/dagger/expert_mapped_target_rad').float()
        if not torch.equal(mapped[mask], u[mask]):
            raise ValueError('Supervision differs from actually executed expert target')
        if (get('obs/camera_time_s') > time_s[:, None]+1e-6).any():
            raise ValueError('Future image in capture')
        past = torch.zeros(n, 61)
        if n > 1:
            past[1:] = torch.cat((request[:-1], u[:-1],
                (time_s[1:]-time_s[:-1]).float()[:, None].expand(-1, 2), torch.ones(n-1, 1)), -1)
        robot = robot_rows(q, get('obs/proprio')[:, 29:58], previous, past, time_s-time_s[0])
        limits = torch.as_tensor(meta['joint_limits_rad'][0], dtype=torch.float32)
        record = dict(robot=robot, command=u, q_reached=get('transition/diagnostics_after/joint_position_rad').float(),
            u_expert=u, time=time_s, joint_limits=limits, supervision_mask=mask, control_segment=segment)
        return record, meta


def publish_method_manifest(plan, method, results):
    """Method-specific NEW entries only; training aggregation preserves old pool."""
    if method not in METHODS:
        raise ValueError(method)
    directory = path(plan['data_root'])/method
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory/'manifest.json'
    if destination.exists():
        existing=Pool(destination)
        expected={r['identity'] for r in results if r.get('accepted_for_training')}
        if set(existing.ids('train'))!=expected:raise ValueError('Published DAgger manifest differs')
        for i in expected:
            e=existing.manifest['entries'][i]
            if sha256(e['path'])!=e['source_sha256']:raise ValueError('Published capture changed')
        return relative(destination)
    records = {}; entries = {}
    for result in results:
        if not result.get('accepted_for_training'):
            continue
        source = path(result['source']); identity = result['identity']
        if sha256(source) != result['source_sha256']:
            raise ValueError('Raw capture bytes changed before publication')
        record, _ = record_from_capture(source, identity)
        if not record['supervision_mask'].any():
            raise ValueError('An accepted suffix must contain actual clean expert commands')
        records[identity] = record
        entries[identity] = dict(path=relative(source), episode=identity, family=result['family'],
            source_sha256=result['source_sha256'], split='train', length=len(record['time']),
            trajectory_kind='expert_takeover_v1', method=method, round_index=1,
            supervision_mask=record['supervision_mask'].tolist(), control_segment=record['control_segment'].tolist(),
            selected_frontend_sha256=plan['methods'][method]['frontend_sha256'])
    observations = directory/'observations.pt'
    torch.save(records, observations)
    manifest = dict(version=DATA_VERSION, observations=relative(observations), observations_sha256=sha256(observations),
        splits=dict(train=list(entries), validation=[]), entries=entries,
        original_manifest=plan['original_manifest'], original_manifest_sha256=plan['original_manifest_sha256'],
        collection_version=VERSION, method=method, round_index=1, physics_hz=120, control_hz=60,
        finger_order=FINGERS, action='transition/target_after_rad; actual clean executed expert suffix only')
    atomic_json(destination, manifest)
    check = Pool(destination)
    for identity in check.ids('train'):
        check.trajectory(identity)
    return relative(destination)


class SensorActorStream:
    """Existing repaired RGB-D/FK teacher actor, kept outside student inputs."""
    def __init__(self, calibration):
        from .sensor_expert_bridge import ActorBridge
        from .sensor_reinitialization import ReinitializingTracker
        self.bridge = ActorBridge(calibration); self.tracker = ReinitializingTracker(calibration)
        self.tick = 0; self.records = []

    def observe(self, packet):
        b = self.bridge; tick = self.tick
        prop = packet['proprio'][0].detach().cpu().numpy()
        target = packet['actuator_target_rad'][0].detach().cpu().numpy()
        geometry = b.robot_geometry(prop)
        obj, hole, quality = self.tracker.update(packet['image'][0].detach().cpu().numpy(),
            packet['depth_valid'][0].detach().cpu().numpy(), b.camera_poses(geometry), geometry, tick)
        b.advance(obj, hole, tick); goal = b.goal(hole)
        actor = b.build(prop, target, obj, goal, geometry)
        if actor.shape != (140,) or not np.isfinite(actor).all():
            raise ValueError('Invalid sensor-only frozen-teacher actor')
        self.records.append(dict(tick=tick, object_est=obj.tolist(), hole_est=hole.tolist(),
            goal_est=goal.tolist(), stage=b.stage, quality=quality, actor=actor.tolist()))
        self.tick += 1
        return torch.from_numpy(actor[None])


def resumed_case(plan, method, spec):
    """A started opportunity is never silently replaced by a second attempt.

    A raw episode atomically finished just before a process failure can be
    recovered from its embedded native result. Partial episodes remain retained
    technical unknowns and are excluded from all supervision.
    """
    identity = 'dagger01_'+method+'_'+str(spec['seed'])
    case_output = path(plan['output'])/method/identity
    result_file = case_output/'result.json'
    if result_file.exists():
        result = read(result_file)
        if any(result.get(k) != v for k,v in dict(spec, identity=identity, method=method).items()):
            raise ValueError('Resumed collection case identity differs')
        if result.get('accepted_for_training'):
            if sha256(result['source']) != result['source_sha256']:
                raise ValueError('Accepted raw episode changed')
            record_from_capture(path(result['source']), identity)
        return result
    if not case_output.exists():
        return None
    source = path(plan['data_root'])/method/identity/'data.h5'
    base = dict(spec, identity=identity, method=method, round_index=1)
    if source.exists():
        from .recording import verify_stream_fields
        with h5py.File(source, 'r') as f:
            result = json.loads(f.attrs['result_json'])
        record, _ = record_from_capture(source, identity)
        result.update(base, source=relative(source), source_sha256=sha256(source),
            verified_source_fields=verify_stream_fields(source),
            expert_valid_ticks=int(record['supervision_mask'].sum()),
            accepted_for_training=bool(result.get('strict_success') and record['supervision_mask'].any()),
            recovered_atomic_complete_capture=True)
    else:
        result = dict(base, software_complete=False, legal=None, technical_unknown=True,
            accepted_for_training=False, reason='interrupted_registered_opportunity',
            preserved_partial_capture=True, replacement_attempt=False)
    atomic_json(result_file, result)
    return result


def collection_summary(results):
    return dict(attempts=len(results), illegal=sum(r.get('legal') is False for r in results),
        technical_unknown=sum(bool(r.get('technical_unknown')) for r in results),
        accepted=sum(bool(r.get('accepted_for_training')) for r in results),
        expert_valid_ticks=sum(int(r.get('expert_valid_ticks', 0)) for r in results),
        autonomous_successes=sum(bool(r.get('autonomous_success')) for r in results),
        teacher_recovery_successes=sum(bool(r.get('strict_success')) and not bool(r.get('autonomous_success')) for r in results))


def aggregate_shared(output, destination):
    """Single common original+DAgger pool; no validation or dev admission.

    Exact duplicate training-data recordings from A/B are represented once and
    retain both collection provenance entries. Byte hashes of selected causal
    sensor datasets plus actual targets/reached states define duplicate content;
    policy identities and teacher internal diagnostics do not create new data.
    Original records, train order, validation order, masks and bytes are kept.
    """
    output = owned_directory(output, 'outputs'); plan = read(output/'plan.json')
    if plan['version'] != VERSION or plan['round_index'] != 1:
        raise ValueError('Exactly one registered matched A/B DAgger round required')
    _, original = verify_completion_gate(plan['gate'])
    destination = owned_directory(destination, 'data')
    source_results = {}; additions = []; duplicates = []; seen = {}
    for method in METHODS:
        result_file = output/method/'result.json'; result = read(result_file)
        if (result.get('version') != VERSION or result.get('software_complete') is not True
                or result.get('method') != method or len(result['rows']) != len(plan['cases'])):
            raise ValueError('Both methods must finish the same registered opportunity count')
        expected = [(c['family'],c['seed'],c['event_seed']) for c in plan['cases']]
        actual = [(c['family'],c['seed'],c['event_seed']) for c in result['rows']]
        if actual != expected:
            raise ValueError('A/B family opportunity distribution differs')
        source_results[method] = dict(path=relative(result_file), sha256=sha256(result_file),
                                      summary=collection_summary(result['rows']))
        for row in result['rows']:
            if row.get('accepted_for_training'):
                if row.get('legal') is not True or row.get('strict_success') is not True:
                    raise ValueError('Only legal complete teacher recoveries may be admitted')
                additions.append((method,row))
    identity = dict(collection_version=VERSION, plan_sha256=sha256(output/'plan.json'),
        original_manifest_sha256=plan['original_manifest_sha256'], source_results=source_results)
    if destination.exists():
        existing = Pool(destination)
        if existing.manifest.get('aggregation_identity') != identity:
            raise ValueError('Existing shared pool has a different immutable identity')
        for item in existing.ids('train')+existing.ids('validation'): existing.trajectory(item)
        return relative(destination)
    entries = copy.deepcopy(original.manifest['entries']); records = dict(original.records)
    splits = copy.deepcopy(original.manifest['splits']); provenance = {}
    for method, row in additions:
        source = path(row['source']); key = row['identity']
        if sha256(source) != row['source_sha256']:
            raise ValueError('Accepted raw source changed before aggregation')
        record, _ = record_from_capture(source, key)
        digest = training_fingerprint(source, key, record)
        origin = dict(method=method, identity=key, source=relative(source), source_sha256=row['source_sha256'])
        if digest in seen:
            canonical = seen[digest]; provenance[canonical].append(origin)
            duplicates.append(dict(identity=key, canonical=canonical, training_sha256=digest))
            continue
        if key in entries:
            raise ValueError('New collection trajectory identity collides with original pool')
        seen[digest] = key; provenance[key] = [origin]; records[key] = record
        entries[key] = dict(path=relative(source), episode=key, family=row['family'],
            source_sha256=row['source_sha256'], split='train', length=len(record['time']),
            trajectory_kind='expert_takeover_v1', method=method, round_index=1,
            supervision_mask=record['supervision_mask'].tolist(),
            control_segment=record['control_segment'].tolist(), training_sha256=digest)
        splits['train'].append(key)
    destination.parent.mkdir(parents=True, exist_ok=True)
    observations = destination.parent/'observations.pt'
    if observations.exists():
        raise FileExistsError('Never replace unknown existing aggregate observations')
    temporary = observations.with_suffix('.pt.tmp'); torch.save(records, temporary); temporary.replace(observations)
    manifest = dict(original.manifest, entries=entries, splits=splits,
        observations=relative(observations), observations_sha256=sha256(observations),
        aggregation_identity=identity, original_manifest=plan['original_manifest'],
        original_manifest_sha256=plan['original_manifest_sha256'],
        dagger_provenance=provenance, duplicates=duplicates,
        shared_methods=list(METHODS), shared_round_index=1, development_data_admitted=False)
    atomic_json(destination, manifest)
    check = Pool(destination)
    for item in check.ids('train')+check.ids('validation'): check.trajectory(item)
    return relative(destination)


def training_fingerprint(source, episode, record):
    digest = hashlib.sha256()
    with h5py.File(source, 'r') as f:
        e = f['episodes'][episode]
        names = []
        for prefix in ('obs','frames'):
            e[prefix].visititems(lambda key, obj: names.append(prefix+'/'+key) if isinstance(obj,h5py.Dataset) else None)
        names += ['transition/target_after_rad', 'transition/diagnostics_after/joint_position_rad']
        for name in sorted(names):
            dataset = e[name]; digest.update(name.encode()); digest.update(str(dataset.shape).encode()); digest.update(dataset.dtype.str.encode())
            for start in range(0,len(dataset),8): digest.update(np.ascontiguousarray(dataset[start:start+8]).tobytes())
    for name in ('supervision_mask','control_segment'):
        digest.update(name.encode()); digest.update(record[name].contiguous().numpy().tobytes())
    return digest.hexdigest()


def collect(output, method, *, device='cuda'):
    """Isolated one-lane Kit worker; never run before both original programs end."""
    output = owned_directory(output, 'outputs'); plan = read(output/'plan.json')
    if plan['version'] != VERSION or method not in METHODS or plan.get('final_test_opened') is not False:
        raise ValueError('Unknown or nontraining DAgger registration')
    if sha256(plan['gate']) != plan['gate_sha256']:
        raise ValueError('Selected completion gate changed')
    if sha256(plan['expert_checkpoint']) != plan['expert_sha256']:
        raise ValueError('Frozen teacher checkpoint changed after registration')
    gate, pool = verify_completion_gate(plan['gate'])
    if plan['methods'] != gate['methods'] or training_cases(pool, [c['family'] for c in plan['cases']]) != plan['cases']:
        raise ValueError('Registered policies or training families changed')
    if any(sha256(p) != digest for p, digest in plan['source_sha256'].items()):
        raise ValueError('Collector source changed after registration')
    method_output = output/method
    method_output.mkdir(exist_ok=True)
    owner_lock=(method_output/'owner.lock').open('a+')
    fcntl.flock(owner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    restored=[resumed_case(plan,method,spec) for spec in plan['cases']]
    if (method_output/'result.json').exists():
        if read(method_output/'result.json').get('software_complete'):
            owner_lock.close();return
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True, device='cpu', fast_shutdown=False,
        kit_args='--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=2 --/persistent/physics/numThreads=2 --/app/extensions/fsWatcherEnabled=false').app
    import isaacsimenvs
    from .native_evaluation import make_env, exit_completed_kit_worker
    from .dual_deployment import SensorController, _Lease
    from .expert import create_expert
    from .environment_rng import IsolatedEnvironment
    from .narrow_data import configure_direct_reset_lanes
    from .live_collision import clearance
    from .position_control import ExpertPositionBridge
    from .takeover_trigger import make_trigger, observe_transition
    from .recording import CompactEpisodeStream, flatten, numpy_tree, post_observation, verify_stream_fields
    from .dual_evaluation import EpisodeMetrics
    from tools.tight_sensor_expert import calibration
    from scripts.tight_layout_20261116.pilot import reset_configuration
    torch.set_num_threads(2); lease = _Lease(seconds=12*3600)
    env = make_env(True, lease, num_envs=1, scene_queries=True, camera_content_validation=True)
    cfg = read(plan['methods'][method]['config']); selected = plan['methods'][method]
    domain = read('configs/tight_state.json')['domain']; results = []
    configure_direct_reset_lanes(env, [reset_configuration(domain, plan['cases'][0]['seed'], .1)])
    player, _ = create_expert(env, path(plan['expert_checkpoint']))
    raw = {}
    hook = player.model.register_forward_hook(lambda module, inputs, value: raw.update(mean=value['mus'].detach().clone()))
    try:
        for case_index,spec in enumerate(plan['cases']):
            if restored[case_index] is not None:
                results.append(restored[case_index]); continue
            identity = 'dagger01_'+method+'_'+str(spec['seed'])
            case_output = method_output/identity; case_output.mkdir(exist_ok=True)
            if (case_output/'result.json').exists():
                old=read(case_output/'result.json')
                if old.get('software_complete'):
                    if old.get('source') and sha256(old['source'])!=old['source_sha256']:raise ValueError('Completed capture changed')
                    results.append(old);continue
            env._direct_lane_reset_configurations[0] = reset_configuration(domain, spec['seed'], .1)
            env.action_control_mode = 'native_command_clipped_pre_delay'
            isolated = IsolatedEnvironment(env, spec['seed']); isolated.reset(spec['seed'])
            isolated.begin_events(spec['event_seed']); player.reset()
            env.action_control_mode = 'absolute_joint_position_target_rad'
            admission = clearance(env, lane=0)
            base = dict(spec, identity=identity, method=method, round_index=1, legal=bool(admission['legal']))
            if not base['legal']:
                result = dict(base, software_complete=True, accepted_for_training=False, reason='illegal_initialization')
                results.append(result); atomic_json(case_output/'result.json', result)
                continue
            cal = calibration(env); atomic_json(case_output/'sensor_calibration.json', cal)
            metadata = env.research_metadata(); metadata['config'] = env.cfg.to_dict()
            metadata.update(trajectory_kind='expert_takeover_v1', family=spec['family'], source_identity=identity,
                teacher_observation_source='repaired_rgbd_fk_actor140_v1', sensor_calibration=cal,
                expert_model_sha256=plan['expert_sha256'], selected_frontend_sha256=selected['frontend_sha256'],
                collection_version=VERSION, round_index=1)
            controller = SensorController(cfg, metadata, checkpoint=selected['frontend'], device=device,
                backend_checkpoint=selected.get('backend'))
            actor_stream = SensorActorStream(cal)
            bridge = ExpertPositionBridge(env, NEVER, ExpertPositionBridge.speed_scheme)
            env._dagger_position_bridge = bridge
            trigger = make_trigger(plan['trigger'], NEVER)
            capture_root = path(plan['data_root'])/method/identity
            if capture_root.exists():raise ValueError('Unknown existing capture cannot be replaced')
            stream = CompactEpisodeStream(capture_root, metadata, identity)
            stream.group.attrs['action_source'] = 'student_then_sensor_expert_position_bridge_v1'
            metrics = EpisodeMetrics(dict(base, cohort='train'))
            guard = (int(env.env_max_goals.max())+2)*(int(env.max_episode_length)+1)
            try:
                for tick in range(guard):
                    lease.check(); start = time.perf_counter(); packet = env.research_packet
                    actor = actor_stream.observe(packet).to(player.intr_reward_coef_embd.device)
                    actor = torch.cat((actor, player.intr_reward_coef_embd), -1)
                    expert = player.get_action(actor, is_deterministic=True).clamp(-1, 1)
                    command = controller.act(packet)
                    bridge.submit(raw['mean'], expert, tick)
                    inference_s = time.perf_counter()-start; sim_start = time.perf_counter()
                    _, _, terminated, truncated, _ = isolated.step(command)
                    transition = env.last_transition
                    controller.observe_execution(transition)
                    transition['expert_actor_input_diagnostic'] = actor
                    transition['expert_shadow_command'] = expert
                    transition['observation_after'] = post_observation(env.research_packet, terminated | truncated)
                    tree = flatten(numpy_tree(dict(obs={k:v for k,v in packet.items() if torch.is_tensor(v)},
                        transition=transition, terminated=terminated, truncated=truncated)))
                    stream.append({k:v[0] for k,v in tree.items()})
                    actual = transition['target_after_rad'][0]
                    metrics.observe(transition, 0, actual, cycle_s=time.perf_counter()-start,
                        inference_s=inference_s, simulation_s=time.perf_counter()-sim_start,
                        terminated=bool(terminated[0]), truncated=bool(truncated[0]))
                    if not bool(transition['dagger']['control_source'][0]):
                        scheduled = observe_transition(trigger, tick, transition)
                        if scheduled is not None:
                            bridge.schedule_takeover(scheduled)
                    if bool((terminated | truncated)[0]):
                        break
                else:
                    raise RuntimeError('Incomplete DAgger episode exceeds original native bound')
                result = metrics.result(); result.update(base, trigger=trigger.receipt(),
                    success=bool(result['strict_success']), autonomous_success=bool(result['strict_success'] and bridge.takeover_tick == NEVER))
                stream.finish(result)
                source = capture_root/'data.h5'
                result.update(source=relative(source), source_sha256=sha256(source),
                    verified_source_fields=verify_stream_fields(source))
                record, _ = record_from_capture(source, identity)
                result.update(expert_valid_ticks=int(record['supervision_mask'].sum()),
                    accepted_for_training=bool(result['strict_success'] and record['supervision_mask'].any()),
                    acceptance_scope='teacher recovery is not autonomous student success')
                atomic_json(case_output/'sensor_actor_records.json', actor_stream.records)
                atomic_json(case_output/'result.json', result); results.append(result)
                atomic_json(method_output/'progress.json', dict(completed=len(results), registered=len(plan['cases'])))
            finally:
                del env._dagger_position_bridge
                if stream.file.id.valid:
                    stream.file.close()  # Preserve a partial capture; never admit it.
        manifest = publish_method_manifest(plan, method, results)
        atomic_json(method_output/'result.json', dict(version=VERSION, software_complete=True, method=method,
            round_index=1, manifest=manifest, rows=results, summary=collection_summary(results), original_manifest_sha256=plan['original_manifest_sha256']))
        exit_completed_kit_worker(method_output)
    finally:
        hook.remove()
        owner_lock.close()
