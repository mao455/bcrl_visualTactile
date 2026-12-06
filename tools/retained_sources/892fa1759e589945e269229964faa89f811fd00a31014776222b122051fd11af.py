"""Independent CPU-only AST fixtures; no owner/worker invocation or CUDA import."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

HERE = Path(__file__).resolve().parent


def function(filename, name, namespace):
    tree = ast.parse((HERE / filename).read_text())
    fn = next(row for row in tree.body if isinstance(row, ast.FunctionDef) and row.name == name)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), filename, 'exec'), namespace)
    return namespace[name]


class Recovery12Review(unittest.TestCase):
    def test_original_job_must_generate_single_worker_token(self):
        # Intercept main: commands() only builds literal argv; no execute().
        from tools import tight_project
        project = function('eval_startup12.py', 'project',
                           dict(sys=sys, MODULE='fixture.eval_startup12'))
        old_main, old_argv = tight_project.main, sys.argv[:]
        old_entry = tight_project.ENTRIES.get('paired_evaluate')
        try:
            tight_project.main = lambda: None
            sys.argv = ['fixture', 'project', 'evaluate']
            project()
            job = dict(version='tight_project_job_v1', operation='evaluate',
                       stages=[dict(entry='paired_evaluate', args=['worker', '--output', '/fixture/wave00'])])
            command = tight_project.commands(job, 'evaluate')[0]
            self.assertEqual(command[3:], ['worker', '--output', '/fixture/wave00'])
        finally:
            tight_project.main, sys.argv = old_main, old_argv
            if old_entry is None:
                tight_project.ENTRIES.pop('paired_evaluate', None)
            else:
                tight_project.ENTRIES['paired_evaluate'] = old_entry

    def test_timeout_boundary_and_natural885_seconds(self):
        expired = function('run_eval_recovery12.py', 'startup_expired', dict(STARTUP_SECONDS=1800))
        self.assertFalse(expired(885.5, 0, initialized=False))
        self.assertFalse(expired(1799.99, 0, initialized=False))
        self.assertTrue(expired(1800, 0, initialized=False))
        self.assertFalse(expired(2000, 0, initialized=True))
        for value in (float('nan'), True, None):
            with self.assertRaises(ValueError): expired(value, 0, initialized=False)

    def test_diagnostic_wrapper_preserves_exact_native_arguments(self):
        wrap = function('eval_startup12.py', 'instrumented_environment', dict(Path=Path))
        calls = []
        sentinel = object()
        def native(root, *args, **kwargs):
            calls.append((root, args, kwargs))
            return sentinel
        output = Path('/fixture/wave00')
        backend = {'kit_tasking_threads': 8, 'physics_threads': 2}
        env = wrap(native, output)
        self.assertIs(env(output, evaluation=True, execution_backend=backend, num_envs=4), sentinel)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][2]['execution_backend'], backend)
        self.assertTrue(calls[0][2]['startup_diagnostics'])
        self.assertTrue(calls[0][2]['evaluation'])
        self.assertEqual(calls[0][2]['num_envs'], 4)
        with self.assertRaises(ValueError): env(Path('/fixture/other'))
        self.assertEqual(len(calls), 1)

    def test_diagnostic_wrapper_does_not_retry_native_exception(self):
        wrap = function('eval_startup12.py', 'instrumented_environment', dict(Path=Path))
        calls = []
        def native(*args, **kwargs):
            calls.append(True)
            raise RuntimeError('native failure')
        with self.assertRaisesRegex(RuntimeError, 'native failure'):
            wrap(native, Path('/fixture/wave00'))(Path('/fixture/wave00'))
        self.assertEqual(calls, [True])

    def test_watchdog_consumes_wave_and_sets_native_stop_without_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'test'
            receipt = Path(temp) / 'audit'
            wave = root / 'wave00'
            wave.mkdir(parents=True)
            receipt.mkdir()
            (root / 'project_status.json').write_text(json.dumps(dict(stage=0, pid=123)))
            (wave / 'run_started.json').write_text(json.dumps(dict(utc=0)))
            read = lambda path: json.loads(Path(path).read_text())
            def write_new(path, value):
                with Path(path).open('x') as stream: json.dump(value, stream)
            expired = function('run_eval_recovery12.py', 'startup_expired', dict(STARTUP_SECONDS=1800))
            ns = dict(STARTUP_SECONDS=1800, time=types.SimpleNamespace(time=lambda:1801),
                      original=types.SimpleNamespace(read=read), startup_expired=expired,
                      write_new=write_new)
            watchdog = function('run_eval_recovery12.py', 'startup_watchdog', ns)
            class Done:
                def wait(self, seconds): return False
            watchdog(Done(), test_root=root, receipt_root=receipt, now=lambda:1801)
            self.assertTrue((root / 'STOP').exists())
            row = read(receipt / 'startup_timeout_wave00.json')
            self.assertTrue(row['entire_wave_consumed'])
            self.assertFalse(row['rerun'])
            self.assertFalse((root / 'wave01').exists())

    def test_native_watcher_recognizes_exact_diagnostic_worker_only(self):
        from outputs.diagnostics.tight_paired_dagger_20261122_01 import resource_watch_v4 as w
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            owner = root / 'evaluation/test'
            wave = owner / 'wave00'
            wave.mkdir(parents=True)
            job_path = root / 'job.json'
            module = 'outputs.diagnostics.tight_paired_dagger_20261122_01.eval_startup12'
            command = ['python', '-m', module, 'worker', '--output', str(wave)]
            job = dict(stages=[dict(entry='paired_evaluate', args=['worker', '--output', str(wave)])])
            job_path.write_text(json.dumps(job))
            (wave / 'plan.json').write_text(json.dumps(dict(resource_root=str(owner))))
            (owner / 'registration.json').write_text(json.dumps(dict(job=str(job_path),
                job_sha256=hashlib.sha256(job_path.read_bytes()).hexdigest(),
                wave_plan_sha256={str(wave):hashlib.sha256((wave/'plan.json').read_bytes()).hexdigest()})))
            (owner / 'project_status.json').write_text(json.dumps(dict(stage=0, pid=2, utc=10, command=command)))
            parent = dict(pid=1, ppid=0, created=1, cwd=str(root), command=['python'])
            child = dict(pid=2, ppid=1, created=9, cwd=str(root), command=command)
            processes = {1:parent, 2:child}
            reg = dict(spec=dict(name='test', owner=owner, module=module, job=job_path), job=job,
                       owner_process=parent, receipt=dict(commands=[command]))
            self.assertEqual(w.registered_worker(2, [reg], root, processes.get)['pid'], 2)
            child['command'] = ['python', '-m', 'unregistered', 'worker', '--output', str(wave)]
            self.assertIsNone(w.registered_worker(2, [reg], root, processes.get))


if __name__ == '__main__': unittest.main()
