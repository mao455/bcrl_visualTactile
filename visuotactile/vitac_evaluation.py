"""Register and execute finite native comparisons; no simulation or control loop."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from .compact import sha256
from .training_resources import atomic_json
from .vitac_data import read_json

PROJECT=Path(__file__).resolve().parents[1]


def sources():
    return {str(p.relative_to(PROJECT)):sha256(p) for folder in ('tools','visuotactile','third_party/vitacformer')
            for p in sorted((PROJECT/folder).rglob('*.py'))}


def specifications(session,seeds,split):
    from .narrow_data import direct_configuration
    from .training_expansion import configuration_for_layout
    from scripts.tight_layout_20261116.pilot import displacement
    layout=dict(version='peg_spacing_reset_v1',distance_m=.1,
                translation_xy_m=displacement(session['domain'],.1).tolist(),hole_unchanged=True)
    rows=[]
    for seed in seeds:
        old=direct_configuration(session['domain'],seed)
        reset=configuration_for_layout(session['domain'],seed,layout)
        spec=dict(identity=f'{split}_{seed}',family=f'vitac_native_{seed}',seed=seed,event_seed=seed+100000,
                  split=split,cohort='fresh',collision_gate='live_collision_mesh_bounds_v1',narrow_reset=reset,layout=layout,
                  reset_admission=dict(unshifted_object_xy_m=old['fixed_start_pose'][:2],
                    object_xy_m=reset['fixed_start_pose'][:2],hole_xy_m=[reset['hole_x_range'][0],reset['hole_y_range'][0]],
                    displacement_xy_m=layout['translation_xy_m'],tolerance_m=1e-5))
        rows.append(spec)
    return rows


def register(root,configuration):
    """Search only registration/data metadata, never sealed result trajectories."""
    root=Path(root).resolve();cfg=read_json(configuration)
    destination=root/'evaluation_registration.json'
    if destination.exists():raise FileExistsError('Preserve the original family registration')
    seeds=cfg['test_seeds']
    if len(seeds)!=32 or len(set(seeds))!=32:raise ValueError('Exactly32 unique preregistered families required')
    import re
    pattern=re.compile(r'(?<![0-9])(?:'+ '|'.join(map(str,seeds))+r')(?![0-9])')
    names={'plan.json','registration.json','registry.json','data.json','manifest.json','families.json','family_registry.json','evaluation_registration.json'}
    checked=[];overlaps=[]
    paths=subprocess.check_output(['rg','--files','outputs/visuotactile','outputs/diagnostics','research_docs/evidence','configs'],text=True).splitlines()
    for name in paths:
        path=PROJECT/name
        if path.name not in names or path.is_symlink() or root in path.resolve().parents:continue
        try:body=path.read_text()
        except (UnicodeDecodeError,OSError):continue
        checked.append(dict(path=name,sha256=sha256(path)))
        found=sorted(set(int(s) for s in pattern.findall(body)))
        if found:overlaps.append(dict(path=name,seeds=found))
    if overlaps:raise ValueError('A proposed test seed overlaps existing metadata: '+repr(overlaps))
    session=read_json(root/'environment.json') if (root/'environment.json').exists() else read_json('configs/vitacformer_environment.json')
    atomic_json(destination,dict(version='vitac_native32_registration_v1',registered_utc=time.time(),configuration=cfg,
        configuration_sha256=sha256(configuration),families=specifications(session,seeds,'test'),
        development=specifications(session,cfg['development_seeds'],'development'),
        overlap_audit=dict(checked=len(checked),files=checked,overlaps=overlaps,
            scope='Existing plan/registration/registry/data/manifest family metadata; no old sealed64 results or trajectories read'),
        selection='fixed final epoch60; no test-dependent tuning, extra training or model selection',
        retry_rule=cfg['retry_rule'],models='Model SHAs are added after final epoch and development acceptance, before any new32 observation'))
    return destination


def stop_owned(child):
    if child.poll() is not None:return
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=15)


def launch(command,out,session,limits):
    """Bound an exact owned worker; first errors and all attempt dirs survive."""
    out=Path(out);start=time.time();reason=None
    with (out/'worker.log').open('x') as log:
        child=subprocess.Popen(command,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    atomic_json(out/'worker_owner.json',dict(pid=child.pid,command=command,started_utc=start))
    try:
        while child.poll() is None:
            now=time.time();initialized=(out/'initialization.json').exists()
            progress=[out/'batch_progress.json',*out.glob('*/progress.json'),*out.glob('*/result.json')]
            newest=max([start]+[p.stat().st_mtime for p in progress if p.exists()])
            if now>=session['deadline']:reason='finite session deadline'
            elif not initialized and now-start>limits['startup_s']:reason='registered startup deadline'
            elif initialized and now-newest>limits['no_progress_s']:reason='registered no-progress deadline'
            elif now-start>limits['worker_wall_s']:reason='registered worker wall deadline'
            if reason:break
            time.sleep(1)
    finally:stop_owned(child)
    atomic_json(out/'worker_exit.json',dict(pid=child.pid,returncode=child.returncode,reason=reason,utc=time.time(),children_reaped=True))
    return dict(returncode=child.returncode,reason=reason,wall_s=time.time()-start)


def make_plan(root,out,session,specs,pairs,cfg,*,test,roles=('V','B')):
    cases=[]
    ordered_roles=list(cfg.get('roles',pairs))
    for index,spec in enumerate(specs):
        offset=spec['seed']%len(ordered_roles)
        for role in ordered_roles[offset:]+ordered_roles[:offset]:
            if role not in roles:continue
            cases.append(dict(name=f'{role}_{spec["seed"]}',role=role,spec=spec,video=False,opportunity='autonomous'))
    plan=dict(kind='autonomous',batch=copy.deepcopy(cfg['template_batch']),
              execution_backend=copy.deepcopy(cfg['execution_backend']),expert_sha256=session['expert_sha256'],
              inference_scheduler_index_mode='host',first_plan_forensics=False,
              visual_arithmetic=session['visual_arithmetic'])
    plan.update(pairs={r:pairs[r] for r in roles},cases=cases,resource_root=session['resource_root'],source_sha256=sources(),
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                test_used=test,expert_permission=False,observe_only=True,paired_queue=True,
                record_sampler_rng=True,sampler_episode_seed=7091,
                cohort='frozen novel family comparison' if test else 'already-opened development acceptance')
    if cfg.get('diagnostic_expert') is not None:
        plan['diagnostic_expert']=copy.deepcopy(cfg['diagnostic_expert'])
        plan['expert_permission']=True  # Explicit shadow/takeover diagnostic, never a student input.
    plan['batch'].update(lanes=len(cases),seed=specs[0]['seed'],ordering='Cyclic policy order per family; bounded physical batches; native indexed reset; observable pairing audit')
    if test:plan['holdout_contract']='layout_final_test_v1'
    else:plan.pop('holdout_contract',None)
    out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'session.json',session);atomic_json(out/'plan.json',plan)
    return plan


def expert_worker(output):
    """Existing original expert, native trial and same actual layout admission."""
    from tools.tight_state import environment
    from .state_benchmark import trial
    from .position_control import ExpertPositionBridge
    from .native_evaluation import exit_completed_kit_worker
    output=Path(output);plan=read_json(output/'plan.json');session=read_json(output/'session.json')
    from .state_resources import lease_for
    lease=lease_for(Path(session['resource_root']),deadline=session['deadline'])
    app,env,player,lease=environment(output,evaluation=True,startup_diagnostics=True,lease=lease)
    atomic_json(output/'initialization.json',dict(utc=time.time(),pid=os.getpid()))
    env.speed_config=dict(ExpertPositionBridge.speed_scheme);rows=[]
    try:
        for case in plan['cases']:
            result=trial(env,lease,output/case['name'],case['spec'],{},player,session['expert_checkpoint'],
                         expert_speed=ExpertPositionBridge.speed_scheme,video=False,capture_dataset=False)
            rows.append(dict(case=case['name'],result=result));atomic_json(output/'results.json',rows)
    except Exception:
        atomic_json(output/'worker_failure.json',dict(utc=time.time(),traceback=traceback.format_exc()))
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush()
        # Kit's interpreter teardown can hang after a Python error. The finite
        # parent owns/reaps this worker; persist the first error before exit.
        os._exit(1)
    atomic_json(output/'result.json',dict(software_complete=True,cases=len(rows),utc=time.time()))
    exit_completed_kit_worker(output)


def positive_control(base, session, cfg, spec):
    """Retry only technical failures of the same already-opened expert case."""
    paths=[base/'expert_positive_native', *[base/f'expert_positive_native_attempt{i:02d}'
           for i in range(2,cfg['max_technical_attempts']+1)]]
    for positive in paths:
        if not positive.exists():
            positive.mkdir(exist_ok=False)
            atomic_json(positive/'session.json',dict(session,execution_backend=cfg['execution_backend']))
            atomic_json(positive/'plan.json',dict(cases=[dict(name='expert_positive',spec=spec)]))
            launch([sys.executable,'-m','tools.vitacformer','expert-worker','--root',str(positive)],
                   positive,session,cfg['limits'])
        result=positive/'expert_positive/result.json'
        if result.exists() and read_json(result).get('software_complete'):
            if not read_json(result).get('success'):
                raise RuntimeError('Expert positive completed without strict success: '+str(result))
            atomic_json(base/'expert_positive_acceptance.json',dict(result=str(result),
                strict_success=True,execution_backend=cfg['execution_backend']))
            return
    raise RuntimeError('Native expert positive control technically incomplete; all attempts retained')


def run(root,configuration):
    """Run development/positive control or fixed final comparison from a config."""
    root=Path(root).resolve();cfg=read_json(configuration);registration=read_json(root/'evaluation_registration.json')
    owner=Path(cfg['resource_root']).resolve();session=read_json(owner/'session.json')
    for p,h in sources().items():
        if p in cfg.get('required_sources',{}) and cfg['required_sources'][p]!=h:raise ValueError('Frozen source drift: '+p)
    baseline=copy.deepcopy(cfg['baseline'])
    for key in ('frontend','backend'):
        baseline[key]=str((PROJECT/baseline[key]).resolve())
        if sha256(baseline[key])!=baseline[key+'_sha256']:raise ValueError('Frozen B changed')
    stage=cfg['stage'];pairs={}
    if cfg.get('expert_positive_control') and stage=='aggregation_development':
        positive_control(root,session,cfg,registration['development'][0])
    if cfg.get('execution_pairs'):
        pairs=copy.deepcopy(cfg['execution_pairs'])
        for role,pair in pairs.items():
            if pair.get('policy_kind')=='vitacformer':
                pair['checkpoint']=str((PROJECT/pair['checkpoint']).resolve())
                if sha256(pair['checkpoint'])!=pair['checkpoint_sha256']:raise ValueError('Registered V checkpoint changed: '+role)
            else:
                if pair!=cfg['baseline']:raise ValueError('Execution comparison B must be the frozen complete baseline')
                pairs[role]=baseline
    elif stage=='aggregation_development':
        old=PROJECT/'outputs/visuotactile/run/vitacformer_migration_20261129_01/training/epoch60.pt'
        if sha256(old)!='841a3e8d931d65fc8bee287364dcba9398f934dba2143652bdf283b4bdf99f98':raise ValueError('Frozen old V changed')
        for role in ('old','author'):
            pairs[role]=dict(policy_kind='vitacformer',checkpoint=str(old),checkpoint_sha256=sha256(old),execution_adapter=baseline['execution_adapter'],
                diagnostic_aggregation='historical_c0a' if role=='old' else None,selection='diagnostic frozen old epoch60')
    else:
        for role,readout in [('first',0),('last',6)]:
            final=root/role/'training/epoch60.pt'
            if not (final.parent/'complete.json').exists():raise ValueError('Both complete formal trainings required')
            pairs[role]=dict(policy_kind='vitacformer',checkpoint=str(final),checkpoint_sha256=sha256(final),execution_adapter=baseline['execution_adapter'],decoder_readout=readout,selection='fixed_epoch60')
        pairs['B']=baseline
    roles=list(pairs)
    base=root/('final32' if stage=='test' else 'aggregation_development' if stage=='aggregation_development' else 'development')
    base.mkdir(exist_ok=True)
    if stage=='test':
        acceptance=root/'aggregation_development/acceptance.json'
        if not acceptance.exists() or not read_json(acceptance)['software_accepted']:raise ValueError('Native development acceptance required')
        frozen=dict(utc=time.time(),pairs=pairs,source_sha256=sources(),registration_sha256=sha256(root/'evaluation_registration.json'),
                    locked_config_sha256={r:sha256(root/r/'locked_config.json') for r in (cfg.get('training_roles') or ['first','last'])},metrics=registration['configuration']['metrics'],
                    retries=registration['retry_rule'],selection='fixed_epoch60',denominator_per_policy=32,
                    operational_amendments={p.name:sha256(p) for p in [root/'physical_batch_amendment.json'] if p.exists()},
                    max_physical_lanes=cfg.get('max_physical_lanes',len(roles)))
        freeze=base/'freeze.json'
        if freeze.exists():
            prior=read_json(freeze)
            for key in ('pairs','source_sha256','registration_sha256','locked_config_sha256','operational_amendments','max_physical_lanes'):
                if prior[key]!=frozen[key]:raise ValueError('Final comparison freeze changed: '+key)
        else:atomic_json(freeze,frozen)
        specs=registration['families']
    elif stage in ('development','aggregation_development'):specs=registration['development']
    else:raise ValueError('Explicit development or test stage required')

    complete={};attempts=[]
    # Attempt limits belong to each opportunity, including attempts predating a
    # batch-size repair. Finished physical outcomes are never scheduled again.
    for index,spec in enumerate(specs):
        counts={r:0 for r in roles}
        offset=spec['seed']%len(roles);ordered=roles[offset:]+roles[:offset]
        for attempt in range(1,cfg['max_technical_attempts']*len(roles)+1):
            out=base/f'family{index:02d}_attempt{attempt:02d}'
            if not out.exists():
                missing=[r for r in ordered if (spec['family'],r) not in complete and counts[r]<cfg['max_technical_attempts']]
                missing=missing[:cfg.get('max_physical_lanes',len(roles))]
                if not missing:break
                plan=make_plan(root,out,session,[spec],pairs,cfg,test=stage=='test',roles=missing)
                cmd=[sys.executable,'-m','tools.tight_evaluate','--output',str(out)]
                if stage=='test':cmd.append('--allow-registered-heldout')
                launch(cmd,out,session,cfg['limits'])
            plan=read_json(out/'plan.json')
            for case in plan['cases']:
                counts[case['role']]+=1
                if counts[case['role']]>cfg['max_technical_attempts']:raise ValueError('Opportunity attempt limit exceeded')
                path=out/case['name']/'result.json'
                if path.exists():
                    result=read_json(path)
                    if result.get('software_complete'):
                        key=(spec['family'],case['role'])
                        if key not in complete:complete[key]=dict(path=str(path),result=result)
            attempts.append(dict(output=str(out),family=spec['family'],attempt=attempt,
                                 opportunity_attempts=dict(counts),
                                 completed_roles=[r for r in roles if (spec['family'],r) in complete]))
            atomic_json(base/'progress.json',dict(completed=len(complete),expected=len(specs)*len(roles),attempts=attempts,utc=time.time()))
            if all((spec['family'],r) in complete for r in roles):break
            # The next attempt contains only technically missing opportunities.
    rows=[dict(family=k[0],role=k[1],**v) for k,v in complete.items()]
    atomic_json(base/'outcomes.json',rows)
    if stage in ('development','aggregation_development'):atomic_json(base/'acceptance.json',dict(software_accepted=len(rows)==len(roles)*len(specs) and all(r['result'].get('legal') for r in rows),
        opportunities=len(rows),strict_successes={r:sum(bool(x['result']['success']) for x in rows if x['role']==r) for r in roles},
        selection_unchanged='fixed_epoch60; development results do not select another checkpoint'))
    atomic_json(base/'complete.json',dict(opportunities=len(rows),denominator=len(specs)*len(roles),utc=time.time(),all_software_complete=len(rows)==len(specs)*len(roles)))
