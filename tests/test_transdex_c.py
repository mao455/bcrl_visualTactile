import inspect
import torch
from visuotactile.transdex_geometry import project_frame,select_points
from visuotactile.transdex_models import ForcePointFusion

def test_optical_depth_and_active_wrist_pose():
 rgb=torch.zeros(3,3,252,448,dtype=torch.uint8);depth=torch.zeros(3,1,252,448);valid=depth.bool()
 depth[2,0,126,224]=2;valid[2,0,126,224]=True
 K=torch.tensor([[500.,0,224],[0,500.,126],[0,0,1]]).repeat(3,1,1)
 poses=torch.tensor([0.,0,0,1,0,0,0]).repeat(3,1);poses[2,0]=.03
 base=torch.tensor([0.,0,0,1,0,0,0]);palm=torch.tensor([.03,0,2.])
 a=project_frame(rgb,depth,valid,poses,K,base,palm,torch.eye(3),torch.zeros(3),torch.tensor(0.),count=2)
 torch.testing.assert_close(a['global_points'][0,:3],torch.tensor([.03,0,2.]),atol=1e-6,rtol=1e-6)
 poses[2,0]+=.02
 b=project_frame(rgb,depth,valid,poses,K,base,palm,torch.eye(3),torch.zeros(3),torch.tensor(0.),count=2)
 torch.testing.assert_close(b['global_points'][0,:3]-a['global_points'][0,:3],torch.tensor([.02,0,0]))
 assert not any('force' in k or 'goal' in k or 'object' in k for k in inspect.signature(project_frame).parameters)

def test_empty_and_short_cloud_mask():
 p,v=select_points(torch.empty(0,6),3);assert not v.any() and not p.any()
 p,v=select_points(torch.ones(1,6),3);assert v.tolist()==[True,False,False]

def test_fusion_preserves_both_samples_and_invalid_measurements():
 torch.manual_seed(1);model=ForcePointFusion().eval();b,t=1,4
 tactile=dict(force_w_N=torch.randn(b,t,5,3),force_local_N=torch.randn(b,t,5,3),
  position_base_m=torch.randn(b,t,5,3),rotation_base=torch.eye(3).expand(b,t,5,3,3),
  time_s=torch.arange(t)[None].double()/120,spatial=torch.randn(b,t,2,384))
 valid=torch.ones(b,t,dtype=torch.bool)
 with torch.no_grad():
  whole=model(tactile,valid,return_sequence=True);state=None;parts=[]
  for start in (0,2):
   result,state=model({k:v[:,start:start+2] for k,v in tactile.items()},valid[:,start:start+2],state,return_state=True,return_sequence=True);parts.append(result)
  torch.testing.assert_close(whole,torch.cat(parts,1),atol=3e-6,rtol=1e-5)
  for substep in (0,1):
   alt={k:v.clone() for k,v in tactile.items()};alt['force_w_N'][:,substep]+=1
   assert (model(alt,valid)-whole[:,-1]).abs().max()>1e-7
  invalid={k:v.clone() for k,v in tactile.items()};invalid['position_base_m'][:]=float('nan')
  assert torch.isfinite(model(invalid,torch.zeros_like(valid))).all()
