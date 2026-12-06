"""Restore the earlier read-only progress watcher under the original pipeline deadline."""
import json,time
from pathlib import Path
attempt=Path(__file__).resolve().parent
state=json.loads((attempt/'RESUME_STATE.json').read_text())
root=attempt.parents[1]
owner=Path(state['owner_root'])
while time.time()<state['pipeline_deadline']:
    report={}
    for role in ('first','last'):
        p=root/role/'training/status.json'
        if p.exists():
            value=json.loads(p.read_text())
            report[role]=dict(epoch=value['epoch'],updates=value['successful_updates'],teacher=value['teacher'])
        if (root/role/'training/complete.json').exists():
            report[role]={'complete':True,'epochs':60,'updates':28560}
    p=root/'final32/progress.json'
    if p.exists():
        value=json.loads(p.read_text())
        report['final32']=dict(closed=value['completed'],opportunities=value['expected'])
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if (root/'pipeline_complete.json').exists():
        break
    failures=[p for p in [owner/'project_failure.json',root/'owners/train_last01/project_failure.json',root/'owners/formal_development01/project_failure.json',root/'owners/final32_01/project_failure.json'] if p.exists()]
    if failures:
        print('NEEDS_INSPECTED_RECOVERY '+str(failures),flush=True)
        break
    time.sleep(min(60,max(0,state['pipeline_deadline']-time.time())))
