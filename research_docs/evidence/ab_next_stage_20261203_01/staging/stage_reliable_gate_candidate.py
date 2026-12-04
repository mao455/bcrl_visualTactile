"""Stage one quality-only gate; no source installation or formal training."""
from pathlib import Path
import ast
from tools.ab_next_stage import ROOT,PROJECT
p=PROJECT/'visuotactile/local_feedback_adapter.py';stage=ROOT/'staging/reliable_gate';stage.mkdir(exist_ok=False)
s=p.read_text();(stage/'original_local_feedback_adapter.py').write_text(s)
old='def validate(value):\n if value not in (PROFILE,CENTER_PROFILE,HISTORY_PROFILE,RECURRENT_PROFILE):'
new="RELIABLE_PROFILE=dict(CENTER_PROFILE,version='sensor_reliable_feedback_adapter_v1',gate_distance='No distance threshold; current measured lost/stale quality only')\n\ndef validate(value):\n if value not in (PROFILE,CENTER_PROFILE,HISTORY_PROFILE,RECURRENT_PROFILE,RELIABLE_PROFILE):"
assert s.count(old)==1;s=s.replace(old,new)
old=" error=geometry[...,38:50].reshape(*geometry.shape[:-1],4,3)"
new=" reliable=(geometry[...,50]<.5)&(geometry[...,51]<=profile['maximum_stale_ticks']/60.+1e-7)\n if profile==RELIABLE_PROFILE:return reliable.to(geometry.dtype)\n"+old
assert s.count(old)==1;s=s.replace(old,new);ast.parse(s);(stage/'local_feedback_adapter.py').write_text(s)
source=ROOT/'staging/center_gate/check_cpu.py';s=source.read_text().replace("stage/'ab_local_feedback.py',",'')
s=s.replace("from visuotactile.local_feedback_adapter import install as original_install,PROFILE","from visuotactile.local_feedback_adapter import install as original_install,CENTER_PROFILE as PROFILE")
s=s.replace('m.PROFILE','m.CENTER_PROFILE').replace('m.CENTER_PROFILE)\n assert eq','m.RELIABLE_PROFILE)\n assert eq')
s=s.replace('gate_new=m.measured_gate(condition,m.CENTER_PROFILE)','gate_new=m.measured_gate(condition,m.RELIABLE_PROFILE)')
s=s.replace('assert torch.allclose(m.measured_gate(g,m.CENTER_PROFILE),torch.tensor([1.,.5,0.,0.,0.]),atol=1e-6)','assert torch.equal(m.measured_gate(g,m.RELIABLE_PROFILE),torch.tensor([1.,1.,1.,0.,0.]))')
s=s.replace('dict(m.CENTER_PROFILE,','dict(m.RELIABLE_PROFILE,').replace('center_positive=','reliable_positive=')
s=s.replace("initial_full_raw_and_memory_exact=True","same_all_initial_tensors=True,initial_full_raw_and_memory_exact=True")
ast.parse(s);(stage/'check_cpu.py').write_text(s)
print(stage)
