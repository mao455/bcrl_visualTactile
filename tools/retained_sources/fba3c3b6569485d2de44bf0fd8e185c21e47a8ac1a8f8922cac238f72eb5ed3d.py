"""Apply the pre-recorded development-only rule after recurrent evaluation closes."""
import json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def select():
    rule_path=ROOT/'fresh_development16_selection_rule.json';rule=read(rule_path)
    assert read(ROOT/rule['required_closed'])['complete']
    assert not (ROOT/'fresh_development16_selection.json').exists()
    models={};ranking={};closed=set()
    for role in 'AB':
        rows=[]
        for name in rule['pool']:
            report=ROOT/name/'summary.json';audit=read(report)
            assert audit['complete'] and not audit['final_test_opened']
            summary=next(r for r in audit['summaries'] if r['role']==role)
            fresh=next(r for r in audit['cohorts'] if r['role']==role and r['cohort']=='fresh8')
            assert summary['opportunities']==16
            batch=Path(summary['final_attempt']).resolve();assert read(batch/'project_exit.json')['children_reaped']
            plan=read(batch/'plan.json');pair=plan['pairs'][role]
            assert sha256(pair['backend'])==pair['backend_sha256'] and sha256(pair['frontend'])==pair['frontend_sha256']
            saved=torch.load(pair['backend'],map_location='cpu',weights_only=False)
            parameters=sum(v.numel() for k,v in saved['model'].items() if k.startswith('local_feedback_adapter.'))
            rows.append(dict(audit=name,audit_sha256=sha256(report),confirmed_success=summary['confirmed_success'],
                fresh_success=fresh['confirmed_success'],adapter_parameters=parameters,batch=str(batch),
                pair=pair,H=summary['H'],K=summary['K']))
            closed.add(str(batch))
        rows.sort(key=lambda r:(-r['confirmed_success'],-r['fresh_success'],r['adapter_parameters'],r['audit']))
        ranking[role]=rows;winner=rows[0]
        # The matched H/K complete parent is shared by all these local heads.
        parent_reg=read(ROOT/f'recurrent_local_r04_{role}_e60_attempt01/registration.json')
        parent=parent_reg['parent_backend'];assert sha256(parent)==parent_reg['parent_backend_sha256']
        models[role]=dict(H=winner['H'],K=winner['K'],parent_backend=parent,parent_sha256=sha256(parent),
            candidate_backend=winner['pair']['backend'],local_sha256=winner['pair']['backend_sha256'],
            candidate_audit=winner['audit'],candidate_template_plan=str(Path(winner['batch'])/'plan.json'))
    for role in 'AB':
        p=ROOT/f'recurrent_local_r04_{role}_e60_attempt01';assert read(p/'project_exit.json')['children_reaped'];closed.add(str(p))
    result=dict(frozen=True,utc=time.time(),rule=str(rule_path),rule_sha256=sha256(rule_path),
        models=models,rankings=ranking,require_closed_roots=sorted(closed),
        selection_uses_final_outcomes=False,final_test_opened=False,
        scope='Development-only ranking across repeatedly used cohorts, not a claimed generalization gain. New16 remains unopened until frozen dispatch.')
    atomic_json(ROOT/'fresh_development16_selection.json',result)
    print(json.dumps(models,ensure_ascii=False))

if __name__=='__main__':select()
