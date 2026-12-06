import json,time,os,signal,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve();start=json.loads((root/'project_job_started.json').read_text());deadline=start['utc']+300
while time.time()<deadline:
 if (root/'project_exit.json').exists() or (root/'batch_progress.json').exists():
  print('Worker exited or began actual control; no intervention');raise SystemExit(0)
 time.sleep(min(1.,max(0.,deadline-time.time())))
state=json.loads((root/'environment_initialization.json').read_text())
if state['current_stage']!='environment_constructor_started' or list(root.glob('r03_*')):
 raise RuntimeError('Unexpected admission state; no automatic action')
pid=start['pid'];cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
assert 'tools.tight_project dagger' in cmd
argv=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
job_path=Path(argv[argv.index(b'--job')+1].decode())
assert json.loads(job_path.read_text())==start['job'] and Path(start['job']['resource_root']).resolve()==root
receipt=dict(utc=time.time(),age_seconds=time.time()-start['utc'],owner_pid=pid,command=cmd,
 reason='Registered300s startup timeout; native environment constructor has not returned',admitted_episodes=0,student_actions=0,retry_eligible=True,attempt=int(root.name.rsplit("attempt",1)[1]),max_attempts=3)
(root/'startup_timeout_decision.json').write_text(json.dumps(receipt,indent=2));os.kill(pid,signal.SIGTERM)
print(json.dumps(receipt))
