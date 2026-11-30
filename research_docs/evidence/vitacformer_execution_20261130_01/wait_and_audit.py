from pathlib import Path
import json,time,subprocess,sys
r=Path(__file__).resolve().parent
while not (r/'pipeline_complete.json').exists():
 if (r/'pipeline_failure.json').exists():raise RuntimeError((r/'pipeline_failure.json').read_text())
 p=r/'final32/progress.json'
 if p.exists():
  x=json.loads(p.read_text());print(time.strftime('%Y-%m-%d %H:%M:%S'),f"正式闭环：{x['completed']}/{x['expected']}软件完结，{len(x['attempts'])}批已记账。",flush=True)
 time.sleep(60)
print('正式机会结束；开始离线审计和轻量导出。',flush=True)
for name in ['audit_and_export.py','postphysics_numeric_audit.py']:
 subprocess.run([sys.executable,str(r/name)],check=True)
print('审计与导出脚本完成；等待核对结果后清理和发布。',flush=True)
