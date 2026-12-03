import time,subprocess,sys
from tools.ab_next_stage import ROOT,read
while not all((ROOT/f'reinitialized_local_r04_{role}_e60_attempt03/project_exit.json').exists() for role in 'AB'):
 assert time.time()<read(ROOT/'session.json')['deadline']-3600
 time.sleep(1)
for role in 'AB':assert read(ROOT/f'reinitialized_local_r04_{role}_e60_attempt03/project_complete.json')['stages']==5
subprocess.run([sys.executable,str(ROOT/'staging/audit_reinitialized_local_r04_fit.py')],check=True)
