"""Local bounded viewing job; two frozen complete policies, no training or retries."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('owner', 'worker', 'cleanup'))
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = json.loads((root/'configuration.json').read_text())
    source = Path(cfg['source_tree']).resolve()
    sys.path.insert(0, str(source))
    from tools.runtime import read, write, sha, proc, kill_owned, supervised_owner, RUN, gpu_pids
    formal = Path(cfg['formal_root']).resolve()
    registry_path = root/'pause_registry.json'
    token = cfg['request_identity']
    deadline = float(cfg['deadline'])
    children = []

    def status(state, **values):
        write(root/'status.json', dict(state=state, utc=time.time(), deadline=deadline,
            request_identity=token, **values))

    def check(limit=None):
        if time.time() >= min(deadline, limit or deadline):
            raise TimeoutError('Finite viewing deadline reached; no retry')
        if (root/'STOP').exists():
            raise InterruptedError('Owned viewing STOP')

    def validate_sources():
        if sha(formal/'source_freeze.json') != cfg['formal_source_freeze_sha256']:
            raise RuntimeError('Formal source registration changed')
        if sha(formal/'session.json') != cfg['formal_session_sha256']:
            raise RuntimeError('Formal session changed; no viewing handoff')
        for name, digest in read(formal/'source_freeze.json').items():
            if sha(source/name) != digest:
                raise RuntimeError('Frozen deployment source changed: '+name)

    def identity_alive(record):
        now = proc(int(record['pid']))
        return now is not None and now['start_ticks'] == record['start_ticks'] and now['state'] != 'Z'

    def unsafe_formal_stage():
        stage = read(formal/'active_stage.json')
        rows = stage.get('active_stages', [stage])
        forbidden = [v for v in rows if any(k in v.get('name', '').lower() for k in ('collect', 'evaluat', 'kit'))
            and v.get('pid') and proc(v['pid']) is not None]
        return forbidden

    def progress_snapshot():
        result = {}
        for front in (formal/'round_02').glob('*/dp'):
            for name in ('training/progress.json', 'cache_progress_index.json', 'vision_acceptance.json'):
                path = front/name
                if path.exists():
                    stat = path.stat()
                    result[str(path)] = [stat.st_mtime_ns, stat.st_size]
        return result

    def active_front_roots():
        stage = read(formal/'active_stage.json')
        rows = stage.get('active_stages', [stage])
        roots = []
        for row in rows:
            pid = row.get('pid')
            if not pid or proc(pid) is None:
                continue
            command = Path('/proc', str(pid), 'cmdline').read_bytes().decode().split('\0')
            if '--root' not in command:
                raise RuntimeError('Active formal worker lacks an inspectable root')
            worker_root = Path(command[command.index('--root')+1]).resolve()
            front = worker_root.parent if worker_root.name == 'training' else worker_root
            expected = [formal/'round_02'/g/'dp' for g in ('QG01', 'G01')]
            if front not in expected:
                raise RuntimeError('Formal stage is outside a safely pausable frontend: '+str(worker_root))
            if not (front/'prepared.json').exists() or not (front/'session.json').exists():
                raise RuntimeError('Formal frontend is not durably prepared')
            registered = read(registry_path) if registry_path.exists() else []
            already_paused = any(Path(r['path']).parent == front for r in registered)
            if not already_paused and row['deadline']-time.time() < 720:
                raise RuntimeError('Formal stage has insufficient unchanged deadline margin for viewing')
            if worker_root.name == 'training':
                lease_root = Path(read(worker_root/'session.json')['external_monitor_root']).resolve()
                if lease_root != front:
                    raise RuntimeError('Actual training lease root differs from prepared frontend')
            roots.append(front)
        return roots

    def add_prepared_pauses(value):
        active = active_front_roots()
        if not active:
            return False
        registry = read(registry_path) if registry_path.exists() else []
        for front in (formal/'round_02'/g/'dp' for g in ('QG01', 'G01')):
            if not (front/'prepared.json').exists() or not (front/'session.json').exists():
                continue
            path = front/'concurrency.json'
            existing = next((r for r in registry if r['path']==str(path)), None)
            if existing:
                if not path.exists() or sha(path) != existing['sha256']:
                    raise RuntimeError('Owned frontend pause changed')
                continue
            if path.exists():
                raise RuntimeError('Existing frontend concurrency file preserved')
            temporary = root/('pause_payload_'+front.parent.name+'.json')
            write(temporary, value)
            record = dict(path=str(path), sha256=sha(temporary), value=value)
            # Registry precedes exclusive publication for crash cleanup.
            registry.append(record)
            write(registry_path, registry)
            os.link(temporary, path)
        registered = {Path(r['path']).parent for r in registry}
        if any(front not in registered for front in active):
            raise RuntimeError('An active formal lease was not paused')
        return True

    def resources_safe():
        path = root/'shared_resources.json'
        if not path.exists():
            return False
        row = read(path)
        settings = read(root/'session.json')['resources']
        return (time.time()-row['utc_epoch'] < 8
            and row.get('gpu_free_mib') is not None
            and row['gpu_free_mib'] >= max(11264, cfg.get('min_gpu_free_mib', settings['min_gpu_free_mib']))
            and row['ram_available_bytes'] >= max(18, cfg.get('min_ram_gib', settings['min_ram_gib']))*1024**3)

    def gpu_quiet():
        path = root/'resources/shared.jsonl'
        if not path.exists():
            return False
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size-65536))
            lines = stream.read().decode().splitlines()
        rows = []
        for line in lines[-8:]:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if time.time()-row['utc_epoch'] <= 4:
                rows.append(row)
        return len(rows)>=3 and all(v.get('gpu_util_percent') is not None and v['gpu_util_percent']<=20 for v in rows)

    def release_pause():
        receipts = []
        registry = read(registry_path) if registry_path.exists() else []
        for record in registry:
            path = Path(record['path'])
            if not path.exists():
                receipts.append(dict(path=str(path), released=False, reason='already_absent'))
                continue
            original = path.stat()
            digest = sha(path)
            value = read(path)
            if value.get('request_identity') != token:
                raise RuntimeError('Frontend pause owner changed: '+str(path))
            if digest == record.get('released_sha256') and value.get('state') == 'released':
                receipts.append(dict(path=str(path), released=True, reason='already_released'))
                continue
            if digest != record['sha256']:
                raise RuntimeError('Frontend pause changed; refusing to overwrite another configuration: '+str(path))
            current = path.stat()
            if (current.st_dev,current.st_ino,current.st_mtime_ns) != (original.st_dev,original.st_ino,original.st_mtime_ns):
                raise RuntimeError('Pause changed during compare-and-release')
            released = dict(value, pause_groups=[], state='released', released_at=time.time())
            temporary = root/('released_'+path.parent.parent.name+'.json')
            write(temporary,released)
            record['released_sha256'] = sha(temporary)
            write(registry_path, registry)
            # Keep a complete empty schedule. Unlinking creates an exists/read
            # TOCTOU in the unmodified formal FullLease reader.
            os.replace(temporary, path)
            receipts.append(dict(path=str(path), released=True, sha256=record['released_sha256']))
        receipt = dict(utc=time.time(), request_identity=token, files=receipts,
            scope='Only own exact frontend pause files atomically released; no formal signals')
        write(root/'pause_released.json', receipt)
        return receipt

    def cleanup():
        errors = []
        for child in reversed(children):
            try:
                kill_owned(child)
            except BaseException as error:
                errors.append(repr(error))
        # ExecStopPost may run after an owner crash. Signal only exact identities
        # created by this request, never formal workers or inferred PID matches.
        path = root/'owned_processes.json'
        if path.exists():
            for record in reversed(read(path)):
                if record.get('request_identity') != token or not identity_alive(record):
                    continue
                try:
                    current = proc(record['pid'])
                    if current['process_group'] != record['pid']:
                        raise RuntimeError('Owned child is no longer its original process-group leader')
                    os.killpg(record['pid'], signal.SIGTERM)
                    end = time.monotonic()+10
                    while identity_alive(record) and time.monotonic()<end:
                        time.sleep(.2)
                    if identity_alive(record):
                        os.killpg(record['pid'], signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except BaseException as error:
                    errors.append(repr(error))
        # A stop-post call should not release admission while an owned GPU
        # worker is still reclaiming its resources.
        end = time.monotonic()+15
        while path.exists() and any(identity_alive(v) for v in read(path)) and time.monotonic()<end:
            time.sleep(.2)
        try:
            released = release_pause()
        except BaseException as error:
            released = dict(released=False, error=repr(error))
            errors.append(repr(error))
        write(root/'cleanup.json', dict(utc=time.time(), errors=errors, pause=released,
            owned_alive=[v for v in read(path) if identity_alive(v)] if path.exists() else []))
        if errors:
            raise RuntimeError('Viewing cleanup requires inspection: '+repr(errors))

    def spawn(arguments, name):
        log = (root/(name+'.log')).open('a')
        try:
            child = subprocess.Popen(RUN+arguments, cwd=source, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            log.close()
        children.append(child)
        record = proc(child.pid)
        if record is None:
            raise RuntimeError('Own '+name+' disappeared before identity capture')
        record.update(role=name, request_identity=token)
        path = root/'owned_processes.json'
        records = read(path) if path.exists() else []
        records.append(record)
        write(path, records)
        return child

    @supervised_owner
    def owner():
        lock = (root/'owner.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root/'owner_started.json').exists():
            raise RuntimeError('Already started; no implicit replay or replacement cases')
        write(root/'owner_started.json', dict(identity=proc(os.getpid()), utc=time.time(),
            configuration_sha256=sha(root/'configuration.json'), plan_sha256=sha(root/'plan.json'),
            session_sha256=sha(root/'session.json'), runner_sha256=sha(__file__)))
        try:
            validate_sources()
            status('WAITING_FORMAL_COLLECTOR_EXIT')
            while identity_alive(cfg['collector']) or unsafe_formal_stage():
                check()
                time.sleep(2)
            check()
            # Frontend preparation is owned by the formal scheduler; never
            # create its output directory or pause a root it has not prepared.
            status('WAITING_PREPARED_FRONTEND')
            while not active_front_roots():
                check()
                time.sleep(1)
            pause_limit = min(deadline, time.time()+min(600, cfg.get('pause_max_seconds', 600)))
            value = dict(mode='bounded_user_requested_viewing', pause_groups=[None, 'Q00', 'QG00', 'QG01', 'G01'],
                request_identity=token, owner=proc(os.getpid()), created=time.time(), deadline=pause_limit,
                reason='Existing frontend FullLease admission only; formal source and deadlines unchanged')
            if not add_prepared_pauses(value):
                raise RuntimeError('Formal frontend stage changed before admission')
            write(root/'pause_receipt.json', dict(value=value, registry=str(registry_path)))
            if unsafe_formal_stage():
                raise RuntimeError('Formal Kit stage appeared before pause admission; no video start')
            monitor = spawn(['-m', 'visuotactile.state_resources', '--root', str(root)], 'monitor')
            status('WAITING_CURRENT_TRAINING_CHUNK', pause_deadline=pause_limit)
            stable = None
            while True:
                check(pause_limit)
                if monitor.poll() is not None:
                    raise RuntimeError('Own monitor exited during admission')
                if unsafe_formal_stage():
                    raise RuntimeError('Formal Kit became active during admission')
                if not add_prepared_pauses(value):
                    raise RuntimeError('Formal frontend disappeared during admission')
                before = progress_snapshot()
                time.sleep(3)
                after = progress_snapshot()
                row = read(root/'shared_resources.json') if (root/'shared_resources.json').exists() else {}
                if before == after and resources_safe() and gpu_quiet():
                    stable = dict(before=before, after=after, interval_seconds=3, utc=time.time(),
                        resources=read(root/'shared_resources.json'))
                    break
            write(root/'admission.json', stable)
            worker = spawn([str(Path(__file__).resolve()), 'worker', '--root', str(root)], 'worker')
            status('RECORDING', worker_pid=worker.pid, pause_deadline=pause_limit)
            while worker.poll() is None:
                check(pause_limit)
                if monitor.poll() is not None:
                    raise RuntimeError('Own resource monitor exited')
                if unsafe_formal_stage() or not add_prepared_pauses(value):
                    raise RuntimeError('Temporary formal frontend admission changed')
                time.sleep(1)
            if worker.returncode != 0:
                raise RuntimeError('Video worker exited '+str(worker.returncode)+'; no retry')
            result = read(root/'result.json')
            if result.get('software_complete') is not True or len(result.get('trials', [])) != 2:
                raise RuntimeError('Both viewing results required')
            if worker.pid in gpu_pids():
                raise RuntimeError('Viewing worker GPU ownership not reclaimed')
            status('COMPLETE', completed=2, formal_trials_added=0)
        except BaseException as error:
            write(root/'owner_error.json', dict(error=repr(error), traceback=traceback.format_exc(), utc=time.time()))
            status('FAILED', error=repr(error), automatic_retry=False)
            raise
        finally:
            cleanup()
            lock.close()

    def worker():
        import torch
        from tools.tight_state import environment
        from visuotactile.state_benchmark import trial, dagger_policy_identity
        from visuotactile.state_resources import lease_for
        from visuotactile.video import verify_video
        from visuotactile.native_evaluation import exit_completed_kit_worker
        registration = read(root/'owner_started.json')
        validate_sources()
        for name, key in [('configuration.json', 'configuration_sha256'), ('plan.json', 'plan_sha256'),
                ('session.json', 'session_sha256')]:
            if sha(root/name) != registration[key]:
                raise RuntimeError('Viewing registration changed: '+name)
        cases = read(root/'plan.json')
        if len(cases) != 2 or {c['group'] for c in cases} != {'QG01', 'G01'}:
            raise RuntimeError('Exactly the frozen A and B cases are allowed')
        s = read(root/'session.json')
        policies = {}
        identities = {}
        for case in cases:
            path = Path(case['checkpoint'])
            if sha(path) != case['checkpoint_sha256']:
                raise RuntimeError('Backend checkpoint drift')
            saved = torch.load(path, map_location='cpu', weights_only=False)
            identity = dagger_policy_identity(saved, str(path))
            if saved['configuration']['base_sha256'] != case['frontend_sha256']:
                raise RuntimeError('Frontend pairing drift')
            expected = 'q_reached' if case['group']=='QG01' else 'u_expert'
            if identity['supervision'] != expected:
                raise RuntimeError('Frontend supervision differs')
            prior = read(case['historical_result_path'])
            if sha(case['historical_result_path']) != case['historical_result_sha256']:
                raise RuntimeError('Historical reference changed')
            if prior['checkpoint_sha256'] != case['checkpoint_sha256'] or prior['seed'] != case['spec']['seed']:
                raise RuntimeError('Viewing reference differs from fixed evaluation')
            original_plan = read(Path(case['historical_result_path']).parents[3]/'evaluation_plan.json')
            original = next(v for v in original_plan if v['identity']==case['spec']['identity'])
            if original['spec'] != case['spec']:
                raise RuntimeError('Viewing reset specification differs from registered evaluation')
            config = saved['configuration']
            if sha(config['residual_statistics_path']) != config['residual_statistics_sha256']:
                raise RuntimeError('Command normalizer changed')
            statistics = torch.load(config['residual_statistics_path'], map_location='cpu', weights_only=False)
            from visuotactile.models.native_dp import load_residual
            rear = load_residual(saved, 'cpu')
            for key in ('robot_mean', 'robot_std', 'action_scale', 'action_offset'):
                if not torch.equal(getattr(rear,key),statistics[key]):
                    raise RuntimeError('Command affine buffers differ: '+key)
            del rear, statistics
            policies[case['group']] = saved
            identities[case['group']] = identity
        write(root/'complete_policy_identities.json', identities)
        pause = read(root/'pause_receipt.json')['value']
        lease = lease_for(root, deadline=min(deadline, pause['deadline']))
        app, env, player, lease = environment(root, True, lease=lease)
        results = []
        for case in cases:
            check(pause['deadline'])
            group = case['group']
            output = root/group/case['spec']['identity']
            status('RECORDING', group=group, identity=case['spec']['identity'], completed=len(results))
            result = trial(env, lease, output, case['spec'], {}, player, case['checkpoint'],
                saved=policies[group], position=True, video=True, expert_checkpoint=s['expert_checkpoint'],
                video_title=f'{group} latest matched round 1 | seed {case["spec"]["seed"]} | viewing rerun | 1x')
            if not result.get('legal') or not result.get('software_complete'):
                raise RuntimeError('Viewing case rejected or software-incomplete; preserve, no retry')
            verified = verify_video(output/'rollout.mp4', expected_frames=result['steps'])
            if verified['frame_rate'] != 60 or verified['shape'] != [316, 1344, 3]:
                raise RuntimeError('Unexpected viewing video rate or dimensions')
            write(output/'video_verified.json', dict(verified, sha256=sha(output/'rollout.mp4')))
            results.append(dict(group=group, result=result, video=str(output/'rollout.mp4'),
                verification=verified, checkpoint_sha256=case['checkpoint_sha256']))
            write(root/'progress.json', dict(completed=len(results), trials=results, utc=time.time()))
        write(root/'result.json', dict(software_complete=True, trials=results, formal_trials_added=0,
            source_tree=str(source), purpose='Outcome-selected viewing reruns, not exact physical replay', utc=time.time()))
        exit_completed_kit_worker(root)

    if args.mode == 'cleanup':
        cleanup()
    elif args.mode == 'owner':
        owner()
    else:
        try:
            worker()
        except BaseException as error:
            write(root/'worker_error.json', dict(error=repr(error), traceback=traceback.format_exc(), utc=time.time()))
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)


if __name__ == '__main__':
    main()
