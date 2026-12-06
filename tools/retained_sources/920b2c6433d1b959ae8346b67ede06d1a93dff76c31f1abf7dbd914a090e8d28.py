import ast,sys,pathlib,json,hashlib,importlib.util,os
import torch
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');S=R/'outputs/maintenance_20261123/source';O=S.parent/'refactor';sys.path.insert(0,str(S));torch.set_num_threads(1)
from tools import tight_fresh_train as after
from visuotactile import position_control as pc
# Compile actual pre-refactor helper bodies with their original global bindings.
s=(R/'tools/tight_fresh_train.py').read_text();nodes={n.name:n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
before=dict(vars(after));exec(compile(ast.fix_missing_locations(ast.Module(body=[nodes[n] for n in ('supervised_conditions','bind_geometry_supervision','predict_on_native_clock')],type_ignores=[])),str(R/'tools/tight_fresh_train.py'),'exec'),before)
class Probe:
 horizon=24
 def predict(self,c,generator,**kw):return torch.randn((len(c),24,29),generator=generator)+c[:,0,None,None]
conditions=torch.tensor([[.25],[-.5],[1.75]]);anchors=torch.tensor([24,60,84]);a=before['predict_on_native_clock'](Probe(),conditions,anchors);b=after.predict_on_native_clock(Probe(),conditions,anchors)
assert torch.equal(a,b)
spec=importlib.util.spec_from_file_location('visuotactile._original_position_control',R/'visuotactile/position_control.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
g=torch.Generator().manual_seed(20261123);target=torch.randn((25,29),generator=g);record=dict(robot=torch.randn((25,178),generator=g),time=torch.arange(25,dtype=torch.float64)/60)
obs1=old.position_robot_history(record,target);obs2=pc.position_robot_history(record,target);assert torch.equal(obs1,obs2)
limits=torch.tensor([[-2.,2.]]).expand(29,-1);previous=torch.linspace(-.8,.8,29)[None].expand(25,-1);u1=old.project_processed_position_targets(target,previous,limits,old.REACHABLE_POSITION_EXECUTION);u2=pc.project_processed_position_targets(target,previous,limits,pc.REACHABLE_POSITION_EXECUTION);assert torch.equal(u1,u2)
# Read real released complete-pair checkpoint structure and tiny normalizers via mmap.
pairs=json.loads((R/'research_docs/evidence/tight_entry_final24_20261122_01/registration.json').read_text())['pairs'];checks=[]
for name,pair in pairs.items():
 dp=pathlib.Path(pair['frontend']);rear=pathlib.Path(pair['backend']);f=torch.load(dp,map_location='cpu',weights_only=False,mmap=True);v=torch.load(rear,map_location='cpu',weights_only=False,mmap=True);cfg=v['configuration'];assert cfg['base_sha256']==pair['frontend_sha256']
 stat=pathlib.Path(cfg['residual_statistics_path']);stat=(stat if stat.is_absolute() else R/stat);stats=torch.load(stat,map_location='cpu',weights_only=False,mmap=True)
 assert hashlib.sha256(stat.read_bytes()).hexdigest()==cfg['residual_statistics_sha256']
 tiny={k:list(v.shape) for k,v in stats.items() if isinstance(v,torch.Tensor)}
 assert tiny and all(torch.isfinite(v).all().item() for v in stats.values() if isinstance(v,torch.Tensor))
 checks.append(dict(pair=name,dp=str(dp),backend=str(rear),dp_epoch=f.get('epoch'),rear_epoch=v.get('epoch'),normalization=str(stat),normalization_sha256=hashlib.sha256(stat.read_bytes()).hexdigest(),normalization_shapes=tiny,dp_state_keys=list(f)[:18],rear_state_keys=list(v)[:18],pair_binding_matches_registered_sha=True,weight_payload_rehashed=False,mmap_cpu_only=True));del f,v,stats
res=dict(fixed_seed=20261123,observations_max_abs=float((obs1-obs2).abs().max()),native_clock_plans_max_abs=float((a-b).abs().max()),projected_actions_max_abs=float((u1-u2).abs().max()),clock_anchors=anchors.tolist(),clock_horizon=24,commit=12,real_pairs=checks,scope='CPU helper/observation/projection parity and mmap checkpoint/normalizer readability; real DINO, full learned DP/Transformer rollout and Isaac Sim GPU replay deferred until original job ends')
(O/'parity.json').write_text(json.dumps(res,indent=2));print(json.dumps({k:v for k,v in res.items() if k!='real_pairs'},indent=2));print('readable real paired checkpoints',len(checks))
