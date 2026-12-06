import copy,json
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.models.native_dp import load_residual
from visuotactile.native_data import residual_batch
from visuotactile.sensor_feedback import attach_records
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.training_resources import atomic_json
torch.set_num_threads(2);rows=[]
def differences(a,b,prefix=''):
 if isinstance(a,dict):
  return {k:v for key in a for k,v in differences(a[key],b[key],prefix+'/'+key).items()}
 if a.dtype==torch.bool:return {prefix:dict(exact=torch.equal(a,b),maximum=int((a!=b).sum()))}
 return {prefix:dict(exact=torch.equal(a,b),maximum=float((a-b).abs().max()))}
for role in 'AB':
 root=ROOT/f'local_feedback_{role}_e60_attempt01';reg=read(root/'registration.json');rear=root/role/'backend'/role
 data=read(rear/'state_data/data.json');identity=data['splits']['train'][0]
 records={identity:torch.load(rear/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)}
 attach_records(records,data,read(rear/'configuration.json')['residual_pair']['sensor_geometry']);record=records[identity]
 parent=load_residual(torch.load(reg['parent_backend'],map_location='cpu',weights_only=False),'cpu')
 child=load_residual(torch.load(rear/'training/comparison_epoch_60.pt',map_location='cpu',weights_only=False),'cpu')
 repeat=copy.deepcopy(parent)
 for chunk in [32,len(record['robot'])]:
  states=[None,None,None]
  with torch.no_grad():
   for start in range(0,len(record['robot']),chunk):
    stop=min(start+chunk,len(record['robot']));inputs=residual_batch([record],start,stop,'cpu');old={k:v for k,v in inputs.items() if k!='sensor_geometry'}
    gate=measured_gate(inputs['sensor_geometry']);outs=[]
    for j,model in enumerate([parent,repeat,child]):
     raw,states[j]=model(inputs if j==2 else old,states[j]);outs.append(raw)
    zero=gate==0
    rows.append(dict(role=role,chunk=chunk,start=start,zero_count=int(zero.sum()),
      repeated_parent_raw=differences(outs[0],outs[1]),state_diff=differences(states[0],states[2]),
      zero_raw_max=float((outs[0]-outs[2])[zero].abs().max()) if zero.any() else None))
 atomic_json(ROOT/'local_zero_diagnostic.json',rows)
print(json.dumps(rows))
