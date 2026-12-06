from pathlib import Path
import json,hashlib
root=Path('outputs/visuotactile/run/ab_next_stage_20261203_01/matched_code')
root.mkdir(exist_ok=True)
files={}
def edit(path):
 s=Path(path).read_text();files[path]=[s,s];return s
def put(path,s):files[path][1]=s
def rep(s,a,b,count=1):
 assert s.count(a)==count,(a,s.count(a),count)
 return s.replace(a,b)
p='visuotactile/inference_planning.py';s=edit(p)
s+='''\n\ndef matched_cadence(contract, stride):
    """New backend cache/deployment identity; source frontend contract is unchanged."""
    validate_planning_stride(stride, contract)
    return dict(version='matched_nominal_cadence_v1', horizon=contract['horizon'],
        planning_stride=stride, frontend_commit=contract['commit'],
        native_hz=contract['native_hz'], physics_hz=contract['physics_hz'],
        inference_steps=contract['inference_steps'], sampler_seed=7091)


def validate_matched_cadence(value, contract=None):
    if value is None: return None
    if not isinstance(value,dict): raise ValueError('Explicit matched cadence mapping required')
    if contract is None:
        contract=dict(horizon=value.get('horizon'), commit=value.get('frontend_commit'),
            native_hz=value.get('native_hz'),physics_hz=value.get('physics_hz'),
            inference_steps=value.get('inference_steps'))
    if value != matched_cadence(contract, value.get('planning_stride')):
        raise ValueError('Matched nominal cadence identity differs')
    if value['horizon'] not in (12,24) or value['inference_steps']!=16:
        raise ValueError('Matched cache requires supported horizon and DDIM16')
    return dict(value)


def backend_planning_profile(payload, stride):
    contract=payload['contract']
    cadence=validate_matched_cadence(payload.get('configuration',{}).get('planning_cadence'),contract)
    if cadence is None: return planning_profile(contract,stride)
    if stride != cadence['planning_stride']:
        raise ValueError('Deployment stride differs from matched backend cache/training')
    return dict(version='matched_backend_deployment_v1',horizon=cadence['horizon'],
        planning_stride=stride,training_cache_stride=stride,frontend_commit=contract['commit'],
        native_hz=contract['native_hz'],physics_hz=contract['physics_hz'],
        plan_hz=contract['native_hz']/stride,inference_steps=contract['inference_steps'],
        planning_cadence=cadence,scope='Frozen source frontend; newly trained backend with matching nominal cache cadence')
'''
put(p,s)
p='visuotactile/native_data.py';s=edit(p)
s=rep(s,"if plan.shape[-2:]!=(24,29) or not 0<=cursor<12:raise ValueError('H24/commit12 nominal cursor differs')\n    index=torch.arange(24,device=plan.device)+cursor\n    return plan[...,index.clamp_max(23),:],index<24", "horizon=plan.shape[-2]\n    if horizon not in (12,24) or plan.shape[-1]!=29 or not 0<=cursor<12:\n        raise ValueError('Unsupported nominal horizon or cursor')\n    index=torch.arange(horizon,device=plan.device)+cursor\n    return plan[...,index.clamp_max(horizon-1),:],index<horizon")
s=rep(s,"scheduler_index_mode='legacy',offline_planning_profile=None,frozen_visual_io=None):", "scheduler_index_mode='legacy',offline_planning_profile=None,frozen_visual_io=None,planning_cadence=None):")
a=s.index('def cache_residual_episode');b=s.index('\ndef cache_visual_pair',a);part=s[a:b]
part=rep(part,"device=next(base.parameters()).device", "device=next(base.parameters()).device\n    from .inference_planning import validate_matched_cadence\n    cadence=validate_matched_cadence(planning_cadence,base.contract)\n    stride=12 if cadence is None else cadence['planning_stride']\n    horizon=base.horizon\n    if cadence is None and horizon!=24: raise ValueError('Non-H24 caches require an explicit cadence contract')")
for old,new in [('tick%12','tick%stride'),('tick//12','tick//stride'),("len(record['time']),12,device=device","len(record['time']),stride,device=device"),('rows//12;cursor=rows%12','rows//stride;cursor=rows%stride'),('torch.arange(24)[None]','torch.arange(horizon)[None]'),('indices.clamp_max(23)','indices.clamp_max(horizon-1)'),('valid=indices<24','valid=indices<horizon'),('plan_cursor=torch.arange(n)%12','plan_cursor=torch.arange(n)%stride')]:
 assert old in part,old;part=part.replace(old,new)
part=part.replace("if cache_identity is not None:result['cache_identity']=dict(cache_identity)","if cache_identity is not None:result['cache_identity']=dict(cache_identity)\n    if cadence is not None:result['planning_cadence']=cadence")
s=s[:a]+part+s[b:];put(p,s)
p='tools/tight_finish.py';s=edit(p)
s=rep(s,'binding, *, offline_planning_profile=None):','binding, *, offline_planning_profile=None, planning_cadence=None):')
s=rep(s,"n=len(record['robot']);actual=residual_observations(entry,record['robot'],record['time'])", "from visuotactile.inference_planning import validate_matched_cadence\n    cadence=validate_matched_cadence(planning_cadence)\n    require(cached.get('planning_cadence')==cadence,'Orphan cadence differs')\n    horizon=24 if cadence is None else cadence['horizon'];stride=12 if cadence is None else cadence['planning_stride']\n    n=len(record['robot']);actual=residual_observations(entry,record['robot'],record['time'])")
s=rep(s,'dict(plans=(n,24,29),plan_valid=(n,24),','dict(plans=(n,horizon,29),plan_valid=(n,horizon),')
s=rep(s,'cursor=torch.arange(n)%12','cursor=torch.arange(n)%stride')
s=rep(s,"torch.arange(24)[None]+cursor[:,None]<24","torch.arange(horizon)[None]+cursor[:,None]<horizon")
s=rep(s,'plans=math.ceil(n/12),recovered_orphan=True','plans=math.ceil(n/stride),recovered_orphan=True')
s=rep(s,"for group,base in v['bases'].items():\n        dest=root/group/'nominal'", "for group,base in v['bases'].items():\n        from visuotactile.inference_planning import validate_matched_cadence\n        cadence=validate_matched_cadence(v.get('planning_cadence'),s['base_contracts'][group])\n        horizon=24 if cadence is None else cadence['horizon'];stride=12 if cadence is None else cadence['planning_stride']\n        dest=root/group/'nominal'")
s=rep(s,"sampler=dict(steps=16,seed=7091,horizon=24,commit=12,prediction='sample'),", "sampler=dict(steps=16,seed=7091,horizon=horizon,commit=12,prediction='sample'),")
s=rep(s,"if planning is not None:identity_fields['cache_offline_planning_profile']=planning", "if cadence is not None:identity_fields['planning_cadence']=cadence\n        if planning is not None:identity_fields['cache_offline_planning_profile']=planning")
s=rep(s,"require(index.get('cache_offline_planning_profile')==planning,'Nominal cache planning profile differs')", "require(index.get('planning_cadence')==cadence,'Nominal cache cadence differs')\n        require(index.get('cache_offline_planning_profile')==planning,'Nominal cache planning profile differs')")
s=rep(s,"recover_residual_cache(path,identity,records[identity],data['entries'][identity],binding,", "recover_residual_cache(path,identity,records[identity],data['entries'][identity],binding,planning_cadence=cadence,")
s=rep(s,"progress=progress,cache_identity=binding,", "progress=progress,cache_identity=binding,planning_cadence=cadence,")
s=rep(s,"plans=math.ceil(len(record['robot'])/12)","plans=math.ceil(len(record['robot'])/stride)")
put(p,s)
p='tools/tight_fresh_backend.py';s=edit(p)
s=rep(s,'frozen_visual_io=None, paired_group_deck=None):','frozen_visual_io=None, paired_group_deck=None, planning_stride=None):')
s=rep(s,"from visuotactile.paired_curve_diagnostics import load as load_curve_diagnostics", "if planning_stride is not None:\n        from visuotactile.inference_planning import matched_cadence\n        v['planning_cadence']=matched_cadence(saved['contract'],planning_stride)\n    from visuotactile.paired_curve_diagnostics import load as load_curve_diagnostics")
s=rep(s,"parser.add_argument('--continue-rear', action='store_true')", "parser.add_argument('--continue-rear', action='store_true')\n    parser.add_argument('--planning-stride',type=int,choices=[3,6,12])")
s=rep(s,'continue_rear=args.continue_rear,offline_anchor_batch=args.offline_anchor_batch,','continue_rear=args.continue_rear,offline_anchor_batch=args.offline_anchor_batch,planning_stride=args.planning_stride,')
put(p,s)
p='visuotactile/anchor_continue.py';s=edit(p)
s=rep(s,"cache_planning=v.get('cache_offline_planning_profile')", "from .inference_planning import validate_matched_cadence\n    cadence=validate_matched_cadence(v.get('planning_cadence'),s['base_contracts'][root.name])\n    if index.get('planning_cadence')!=cadence:raise ValueError('Backend and cache cadence differ')\n    cache_planning=v.get('cache_offline_planning_profile')")
s=rep(s,"if records[identity].get('cache_offline_planning_profile')!=cache_planning:","if records[identity].get('planning_cadence')!=cadence:\n            raise ValueError('Nominal episode cadence differs: '+identity)\n        if records[identity].get('cache_offline_planning_profile')!=cache_planning:")
put(p,s)
p='visuotactile/native_controller.py';s=edit(p)
s=rep(s,"if base['contract']!=saved['contract']:raise ValueError('Residual/base contract differs')", "if base['contract']!=saved['contract']:raise ValueError('Residual/base contract differs')\n        from .inference_planning import backend_planning_profile\n        self.inference_planning=backend_planning_profile(saved,planning_stride)")
put(p,s)
p='tools/tight_fresh_rollouts.py';s=edit(p)
s=rep(s,"from visuotactile.inference_planning import planning_profile\n    profiles={role:planning_profile(torch.load(pair['frontend'],map_location='cpu',weights_only=False)['contract'],planning_stride) for role,pair in pairs.items()}", "from visuotactile.inference_planning import backend_planning_profile\n    profiles={role:backend_planning_profile(torch.load(pair['backend'],map_location='cpu',weights_only=False),planning_stride) for role,pair in pairs.items()}")
put(p,s)
manifest={}
for name,(old,new) in files.items():
 p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(new)
 compile(new,name,'exec')
 manifest[name]={'before_sha256':hashlib.sha256(old.encode()).hexdigest(),'after_sha256':hashlib.sha256(new.encode()).hexdigest()}
(root/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('Staged',len(files),'files; no production changes')
