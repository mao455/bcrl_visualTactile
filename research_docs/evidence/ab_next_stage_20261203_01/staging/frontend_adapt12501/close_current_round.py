"""Record closure after all current owners/monitors/supervisors exit; never kill or dispatch."""
import json
import os
import time
from pathlib import Path

ROOT=Path('/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/ab_next_stage_20261203_01')
def read(p): return json.loads(p.read_text())
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
learning=read(ROOT/'frontend_adapt12501_local_learning_transition01.json')
evaluation=read(ROOT/'frontend_adapt12501_local_eval_transition01.json')
assert learning['evaluation_exit_code']==0 and learning['finished_utc']
assert evaluation['finished_utc']
assert read(ROOT/'frontend_adapt12501_local_audit_v1/summary.json')['all_attempts_reaped']
assert read(ROOT/'frontend_adapt12501_local_training_complete.json')['all_learning_owners_reaped']
pids={learning['pid'],learning['evaluation_transition_pid'],evaluation['pid']}
jobs=[]
for row in learning['learning']+evaluation['attempts']:
    root=Path(row['root'])
    assert row['exit_code']==0
    assert read(root/'project_exit.json')['children_reaped']
    assert read(root/'project_complete.json')
    monitor=read(root/'monitor_exit.json')
    pids.update([row['owner_pid'],monitor['pid'],read(root/'project_status.json')['pid']])
    jobs.append(dict(root=str(root),owner_pid=row['owner_pid'],monitor_pid=monitor['pid'],
                     project_exit=read(root/'project_exit.json'),monitor_ended=monitor['ended']))
checks=[]
for pid in sorted(pids):
    path=Path(f'/proc/{pid}/cmdline')
    cmd=path.read_bytes().replace(b'\0',b' ').decode(errors='replace') if path.exists() else None
    assert cmd is None,(pid,cmd)
    checks.append(dict(pid=pid,exists=False))
stray=[]
for path in Path('/proc').glob('[0-9]*/cmdline'):
    if int(path.parent.name)==os.getpid():continue
    try:cmd=path.read_bytes().replace(b'\0',b' ').decode(errors='replace')
    except (FileNotFoundError,ProcessLookupError,PermissionError):continue
    # Ignore a shell containing this checker text; only actual Python scientific commands.
    executable=cmd.split(' ',1)[0]
    if 'python' in executable and 'frontend_adapt12501' in cmd:
        stray.append(dict(pid=int(path.parent.name),command=cmd))
assert not stray,stray
write(ROOT/'frontend_adapt12501_process_closure.json',dict(utc=time.time(),jobs=jobs,pid_checks=checks,
    supervisor_exit_code=learning['evaluation_exit_code'],all_owned_processes_gone=True,stray_current_round_processes=stray,
    unrelated_processes_untouched=True,scope='Current round training/evaluation owners, monitors, and orchestration; no kill, no new task'))
stop=read(ROOT/'frontend_adapt12501_stop_after_round.json')
stop.update(status='stopped_after_current_round',completed_utc=time.time(),training_complete=True,
            registered_development_complete=True,all_owned_processes_gone=True,
            remaining_scope='report and publication only; no research continuation')
write(ROOT/'frontend_adapt12501_stop_after_round.json',stop)
print(json.dumps(dict(stopped=True,checked_pids=len(checks),jobs=len(jobs))))
