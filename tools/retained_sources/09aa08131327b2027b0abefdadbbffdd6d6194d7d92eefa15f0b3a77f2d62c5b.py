"""C-only process-tree supervision, including descendants in new sessions."""
import os,signal,subprocess,time
from pathlib import Path
import psutil
from visuotactile.training_resources import atomic_json

def launch(command,out,session,limits):
 out=Path(out);start=time.time();reason=None;known={}
 with (out/'worker.log').open('x') as log:
  child=subprocess.Popen(command,cwd=Path.cwd(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 def collect():
  for pid in [child.pid,*known]:
   try:
    p=psutil.Process(pid)
    if pid in known and p.create_time()!=known[pid]['created']:continue
    for q in [p,*p.children(recursive=True)]:
     known[q.pid]=dict(pid=q.pid,created=q.create_time(),argv=q.cmdline())
   except (psutil.NoSuchProcess,psutil.AccessDenied):pass
 def alive(row):
  try:
   p=psutil.Process(row['pid']);return p if p.create_time()==row['created'] and p.status()!=psutil.STATUS_ZOMBIE else None
  except psutil.NoSuchProcess:return None
 atomic_json(out/'worker_owner.json',dict(pid=child.pid,command=command,started_utc=start,supervision='C full descendant tree with PID creation identity'))
 try:
  while child.poll() is None:
   collect();now=time.time();initialized=(out/'initialization.json').exists()
   paths=[out/'batch_progress.json',*out.glob('*/progress.json'),*out.glob('*/result.json')]
   newest=max([start]+[p.stat().st_mtime for p in paths if p.exists()])
   if now>=session['deadline']:reason='finite session deadline'
   elif not initialized and now-start>limits['startup_s']:reason='registered startup deadline'
   elif initialized and now-newest>limits['no_progress_s']:reason='registered no-progress deadline'
   elif now-start>limits['worker_wall_s']:reason='registered worker wall deadline'
   if reason:break
   time.sleep(.5)
 finally:
  collect()
  if child.poll() is None:child.terminate()
  # Let the unified owner unwind; retain identities of separately sessioned children.
  until=time.time()+3
  while child.poll() is None and time.time()<until:collect();time.sleep(.1)
  for row in list(known.values()):
   p=alive(row)
   if p:
    try:p.terminate()
    except psutil.NoSuchProcess:pass
  until=time.time()+12
  while any(alive(r) for r in known.values()) and time.time()<until:time.sleep(.1)
  for row in known.values():
   p=alive(row)
   if p:
    try:p.kill()
    except psutil.NoSuchProcess:pass
  child.wait(timeout=15)
  until=time.time()+3
  while any(alive(r) for r in known.values()) and time.time()<until:time.sleep(.1)
  left=[r for r in known.values() if alive(r)]
  atomic_json(out/'worker_exit.json',dict(pid=child.pid,returncode=child.returncode,reason=reason,utc=time.time(),children_reaped=not left,observed_processes=list(known.values()),remaining=left))
  if left:raise RuntimeError('C descendants remain; no next launch permitted')
 return dict(returncode=child.returncode,reason=reason,wall_s=time.time()-start)
