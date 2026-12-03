import copy,json
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.models.native_dp import load_residual
from visuotactile.native_data import residual_batch
from visuotactile.sensor_feedback import attach_records
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.training_resources import atomic_json
torch.set_num_threads(2);rows=[]
for role in 'AB':
 root=ROOT/f'local_feedback_{role}_e60_attempt01';reg=read(root/'registration.json');rear=root/role/'backend'/role
 data=read(rear/'state_data/data.json');identity=data['splits']['train'][0]
 records={identity:torch.load(rear/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)}
 attach_records(records,data,read(rear/'configuration.json')['residual_pair']['sensor_geometry']);record=records[identity]
 parent=load_residual(torch.load(reg['parent_backend'],map_location='cpu',weights_only=False),'cpu')
 child=load_residual(torch.load(rear/'training/comparison_epoch_60.pt',map_location='cpu',weights_only=False),'cpu')
 inputs=residual_batch([record],0,32,'cpu');old={k:v for k,v in inputs.items() if k!='sensor_geometry'}
 assert not measured_gate(inputs['sensor_geometry']).any()
 for freeze in [False,True]:
  parent.requires_grad_(not freeze)
  for fast in [True,False]:
   torch.backends.mha.set_fastpath_enabled(fast)
   for mode in ['no_grad','inference']:
    with (torch.no_grad() if mode=='no_grad' else torch.inference_mode()):
     a,sa=parent(old);b,sb=child(inputs)
    rows.append(dict(role=role,parent_frozen=freeze,mha_fastpath=fast,mode=mode,raw_exact=torch.equal(a,b),raw_max=float((a-b).abs().max())))
atomic_json(ROOT/'local_zero_kernel_diagnostic.json',rows);print(json.dumps(rows))
