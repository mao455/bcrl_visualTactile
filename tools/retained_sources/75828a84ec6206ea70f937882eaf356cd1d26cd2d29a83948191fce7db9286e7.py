"""Preregister actual student-state corrections for selected learned A/B pairs."""
import copy,json,subprocess,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,SOURCE,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.training_expansion import make_registry,registry_binding
from visuotactile.state_benchmark import dagger_policy_identity,dagger_configuration
from visuotactile.position_control import ExpertPositionBridge
from visuotactile.phase_takeover import profile as phase
from visuotactile.adaptive_takeover import profile as adaptive
from visuotactile.deviation_takeover import profile as regression
from visuotactile.cadence_collection import profile,validate


def prepare():
    result=read(ROOT/'fresh_local_development_20261204_01/audit_v1/summary.json')
    assert result['complete'] and result['all_attempts_reaped']
    screen=read(ROOT/'local_alignment_screen_replay.json')
    assert any(x['cohort']=='fresh8' and x['screen']=='adaptive_never_alignment' and x['covered_failed']>0 for x in screen['summary'])
    query=subprocess.run(['rg','-l','--no-ignore',r'2912041[01][0-9]\b','configs','research_docs','outputs/visuotactile/run','--glob','*registration*.json','--glob','plan.json','--glob','*registry*.json'],cwd=PROJECT,capture_output=True,text=True)
    assert query.returncode==1 and not query.stdout,(query.returncode,query.stdout)
    parent=ROOT/'correction_round04_attempt01';parent.mkdir(exist_ok=False)
    base_session=read(ROOT/'session.json')
    from scripts.tight_layout_20261116.pilot import displacement
    base_session['layout']=dict(version='peg_spacing_reset_v1',distance_m=.1,translation_xy_m=displacement(base_session['domain'],.1).tolist(),hole_unchanged=True)
    seeds=list(range(291204100,291204116))
    sources={r:ROOT/'correction_round03_attempt01/learning_data_attempt01'/r/'state_data/data.json' for r in 'AB'}
    assert not set(seeds)&set(read(ROOT/'registration.json')['seeds']['final_reserve'])
    assert not set(seeds)&set(read(ROOT/'correction_round01_recovery01/registration.json')['families'])
    old=PROJECT/'outputs/diagnostics/tight_paired_dagger_20261122_01'
    registry=make_registry('ab20261204_r04',base_session['domain'],seeds,sources,
        old/'all_historical_partitions.json',old/'all_frozen_families.json',created_utc=time.time(),reset_layout=base_session['layout'])
    atomic_json(parent/'training_expansion_registry.json',registry)
    binding=registry_binding(parent/'training_expansion_registry.json')
    # Final model paths are frozen by the separate development selection receipt.
    selection=read(ROOT/'correction_round04_selection.json');pairs={};profiles={}
    for role in 'AB':
        selected=selection[role];path=Path(selected['backend']);saved=torch.load(path,map_location='cpu',weights_only=False)
        assert sha256(path)==selected['backend_sha256']
        pairs[role]=dagger_policy_identity(saved,str(path));profiles[role]=profile(pairs[role],saved,selected['K'])
    cases=[];screens=[adaptive('alignment',never_entered_only=True)]*len(seeds)
    for index,row in enumerate(registry['families'].values()):
        for role in 'AB':
            name=f'r04_{role}_{row["seed"]}'
            spec=dict(identity=name,family=row['family'],split='train',cohort='dagger_train',source_identity=row['source_identity'],
                seed=row['seed'],event_seed=row['seed']+100000,narrow_reset=copy.deepcopy(row['narrow_reset']),
                collision_gate='live_collision_mesh_bounds_v1',takeover_tick=10**9,training_expansion=binding,
                initial_configuration_sha256=row['configuration_sha256'],layout=base_session['layout'])
            from visuotactile.narrow_data import direct_configuration
            plain=direct_configuration(base_session['domain'],row['seed']);reset=row['narrow_reset']
            spec['reset_admission']=dict(unshifted_object_xy_m=plain['fixed_start_pose'][:2],object_xy_m=reset['fixed_start_pose'][:2],
                hole_xy_m=[reset['hole_x_range'][0],reset['hole_y_range'][0]],displacement_xy_m=base_session['layout']['translation_xy_m'],tolerance_m=1e-5)
            bridge=dict(version=ExpertPositionBridge.version,expert_speed=ExpertPositionBridge.speed_scheme,trigger=screens[index])
            dagger_configuration(bridge,spec,read(sources[role]))
            cases.append(dict(name=name,role=role,spec=spec,dagger=bridge,video=False,source_data=str(sources[role])))
    registration=dict(version='ab_correction_cycle_v1',utc=time.time(),pairs=pairs,cases=cases,profiles=profiles,
        selection_receipt=str(ROOT/'correction_round04_selection.json'),selection_sha256=sha256(ROOT/'correction_round04_selection.json'),
        opportunities=32,families=seeds,exclusion_search=dict(command=query.args,returncode=query.returncode,matching_files=query.stdout),screen_replay_sha256=sha256(ROOT/'local_alignment_screen_replay.json'),screen_cycle=screens,expert_is_training_only=True,
        purpose='Fresh training families: existing adaptive alignment stall with held12 and never-entered15mm, root<=90mm,36tick progress window,two causal confirmations; no fixed-time fallback',
        training_plan='Admit only verified successful actual expert suffixes, preserve full causal prefix; then matched local-head learning from the original frozen complete parents; same92-plus-successful-new-suffix pool, fixed60 full passes; no frontend or inherited rear updates. No new learning if rescue yields no admissible labels',
        scope='Training collection with sixteen fresh families, same never-entry alignment-stall screen for both local policies; not autonomous evaluation or a physical counterfactual; all outcomes retained',
        retry_policy=read(ROOT/'registration.json')['retry_policy'],final_test_opened=False)
    atomic_json(parent/'registration.json',registration)
    declaration=dict(path=str(parent/'registration.json'),sha256=sha256(parent/'registration.json'))
    for role in 'AB':
        k=selection[role]['K'];out=parent/f'collect_{role}_attempt01';out.mkdir()
        session=copy.deepcopy(base_session);session.update(resource_root=str(out),owned_worker_roots=[str(out)],planning_hz=60/k)
        atomic_json(out/'session.json',session)
        template=read(ROOT/f'matched_eval_{role}_k{k:02d}_attempt01/plan.json')
        plan=dict(kind='takeover',stage_takeover_contract='layout_multistage_only_v1',never_fallback=10**9,
            round_index=4,pairs={role:pairs[role]},cases=[c for c in cases if c['role']==role],
            source_root=str(ROOT/'correction_round03_attempt01/learning_data_attempt01'),resource_root=str(out),source_data_sha256={role:sha256(sources[role])},
            source_session_sha256=sha256(out/'session.json'),test_used=False,utc=time.time(),
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))},
            batch=copy.deepcopy(template['batch']),execution_backend=template['execution_backend'],expert_sha256=session['expert_sha256'],
            inference_scheduler_index_mode='host',record_sampler_rng=True,paired_queue=True,
            planning_stride=k,inference_planning={role:profiles[role]['inference_planning']},collection_cadence={role:profiles[role]},
            cadence_profile=dict(version='synchronized_cadence_wall_v1',warmup_ticks=12),
            training_expansion_registry=binding,collection_registration=declaration,
            selection='Only successful actual expert suffixes; all outcomes and missing labels retained')
        plan['batch'].update(seed=seeds[0],verification_workers=0,writer_bytes=256<<20)
        validate(plan);atomic_json(out/'plan.json',plan)
        job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'correction_r04_{role}_attempt01.json'
        atomic_json(job,dict(version='tight_project_job_v1',operation='dagger',resource_root=str(out),
            stages=[dict(entry='dagger',args=['--output',str(out)])]))
        print(json.dumps(dict(role=role,root=str(out),job=str(job))))

if __name__=='__main__':prepare()
