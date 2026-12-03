import copy,torch,pytest
from visuotactile import native_data
from visuotactile.offline_planning import matched_profile,predict_contiguous
from visuotactile.inference_planning import matched_cadence
from test_residual_cache_planning import Base,cache_fixture
class DynamicBase(Base):
 def __init__(self,horizon):
  super().__init__('q_reached');self.horizon=horizon
  self.contract.update(horizon=horizon,commit=12,native_hz=60,physics_hz=120,inference_steps=16)
  if horizon==12:self.contract['prediction_window']='trained_h12_v1'
 def predict(self,condition,generator,**kw):
  self.calls.append(('predict',len(condition)))
  streams=generator if isinstance(generator,list) else [generator]
  return torch.cat([torch.randn((1,self.horizon,29),generator=g) for g in streams])*.01+condition[:,:1,None]
@pytest.mark.parametrize('horizon',[12,24])
@pytest.mark.parametrize('stride',[3,6,12])
@pytest.mark.parametrize('batch',[1,2,8])
def test_complete_causal_cache_parity(tmp_path,monkeypatch,horizon,stride,batch):
 row,binding,entry,lease=cache_fixture(tmp_path,monkeypatch)
 first,second=DynamicBase(horizon),DynamicBase(horizon)
 options=dict(transfer_mode='episode',scheduler_index_mode='host',cache_identity=binding,planning_cadence=matched_cadence(first.contract,stride))
 rng=torch.get_rng_state().clone()
 serial=native_data.cache_residual_episode(first,row,entry,lease,**options)
 batched=native_data.cache_residual_episode(second,row,entry,lease,offline_planning_profile=matched_profile(batch,horizon,stride),**options)
 for field in ['plans','base','previous_nominal','target','visual','robot','supervision_mask','control_segment','plan_valid','plan_cursor']:
  assert torch.equal(serial[field],batched[field]),field
 assert torch.equal(rng,torch.get_rng_state())
 assert [c for c in first.calls if c[0]=='observe']==[c for c in second.calls if c[0]=='observe']
 assert batched['plans'].shape==(47,horizon,29)
@pytest.mark.parametrize('horizon',[12,24])
@pytest.mark.parametrize('stride',[3,6,12])
def test_rng_prefix_gaps_and_global_isolation(horizon,stride):
 ticks=torch.tensor([2,3,4,7,8,11])*stride
 condition=torch.arange(18).reshape(6,3).float()/10
 model=DynamicBase(horizon);rng=torch.get_rng_state().clone()
 g=torch.Generator().manual_seed(7091);expected=[]
 for tick in range(0,int(ticks[-1])+stride,stride):
  if tick in ticks:expected.append(model.predict(condition[(ticks==tick).nonzero()[0]],g))
  else:torch.randn((1,horizon,29),generator=g)
 actual=predict_contiguous(model,condition,ticks,configuration=matched_profile(8,horizon,stride))
 assert torch.equal(actual,torch.cat(expected)) and torch.equal(rng,torch.get_rng_state())
@pytest.mark.parametrize('field,value',[('planning_interval_ticks',4),('seed',2),('noise_draw_shape',[1,13,29]),('inference_steps',8)])
def test_profile_cannot_silently_change(field,value):
 profile=matched_profile(8,12,3);profile[field]=value
 with pytest.raises(ValueError):predict_contiguous(DynamicBase(12),torch.zeros(1,3),torch.tensor([0]),configuration=profile)
