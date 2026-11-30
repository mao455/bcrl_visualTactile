"""Recomputable numeric summaries and lightweight publication of frozen outcomes."""
import csv
import gzip
import json
from pathlib import Path
import shutil
import numpy as np
from scipy.stats import beta
from .compact import sha256
from .training_resources import atomic_json
from .vitac_data import read_json


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(max(0,mid-half)),float(min(1,mid+half))]


def paired_interval(v,b):
    delta=np.asarray(v,dtype=np.int8)-np.asarray(b,dtype=np.int8);n=len(delta)
    if not n:return dict(n=0,paired_difference_pp=None,paired_bootstrap95_pp=None)
    rng=np.random.default_rng(20261129)
    draws=np.concatenate([delta[rng.integers(0,n,(10000,n))].mean(1) for _ in range(20)])
    wins=int((delta==1).sum());losses=int((delta==-1).sum())
    def cp(k):
        # Bonferroni intervals for both discordance probabilities: their
        # simultaneous subtraction is conservative even for a zero bootstrap.
        return [0. if k==0 else float(beta.ppf(.0125,k,n-k+1)),
                1. if k==n else float(beta.ppf(.9875,k+1,n-k))]
    a,c=cp(wins),cp(losses)
    return dict(n=n,paired_difference_pp=float(delta.mean()*100),
                paired_bootstrap95_pp=(np.quantile(draws,[.025,.975])*100).tolist(),
                conservative_paired95_pp=[100*(a[0]-c[1]),100*(a[1]-c[0])],
                wins=wins,losses=losses,both_success=int((np.asarray(v)&np.asarray(b)).sum()),
                both_failure=int(((np.asarray(v)==0)&(np.asarray(b)==0)).sum()),
                method='family paired percentile bootstrap200000/seed20261129; conservative simultaneous exact-binomial discordance bounds also shown')


def episode_metric_inputs(directory):
    import h5py
    p=Path(directory)/'numeric.h5'
    if not p.exists():return None
    with h5py.File(p) as f:
        tr=f['episode/transition'];obj=tr['diagnostics_after/object_pose_w'][:]
        forces=tr['object_contact_force_w'][:];key=tr['native_keypoints_max_dist'][:]
        before=tr['diagnostics_before/successes'][:];after=tr['diagnostics_after/successes'][:]
    return dict(obj=obj,forces=forces,key=key,before=before,after=after)


def metrics_from_inputs(obj,forces,key,before,after):
    count=(np.linalg.norm(forces,axis=-1)>.1).sum(-1).min(-1)
    held=np.zeros(len(obj),bool);run=0
    if len(obj)>=48:
        good=(count>=2)&(obj[:,2]>=np.median(obj[24:48,2])+.02)
        for i,value in enumerate(good):
            run=run+1 if value else 0;held[i]=run>=12 and i>=47
    near=held&(key<=.060)&(before==0);gate=(key<=.015)&(before==0)
    def first(mask):
        x=np.flatnonzero(mask);return int(x[0]) if len(x) else None
    return dict(geometry_observed=True,held12=bool(held.any()),first_held_tick=first(held),
                held_near_hole60=bool(near.any()),first_held_near_hole60_tick=first(near),
                first_native15mm_gate=bool(gate.any()),first_native15mm_gate_tick=first(gate),
                native_cumulative10_first_subgoal=bool((after>=1).any()),first_native_subgoal_tick=first(after>=1),
                minimum_stage0_keypoint_m=float(np.min(key[before==0])) if (before==0).any() else None)


def episode_metrics(directory):
    values=episode_metric_inputs(directory)
    return metrics_from_inputs(**values) if values is not None else dict(geometry_observed=False)


def export_evaluation(source,destination):
    """Publish numeric audit inputs and every attempt, without images/weights."""
    source=Path(source);destination=Path(destination);manifest=[]
    if not source.exists():return
    for path in sorted(source.rglob('*')):
        if not path.is_file() or path.is_symlink():continue
        relative=path.relative_to(source);target=destination/relative
        if path.suffix=='.json' and path.name not in ('progress.json','batch_progress.json'):
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        elif path.name=='trace.npz':
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        elif path.suffix=='.log':
            target=target.with_suffix(target.suffix+'.gz');target.parent.mkdir(parents=True,exist_ok=True)
            with path.open('rb') as src,gzip.open(target,'wb') as dst:shutil.copyfileobj(src,dst)
        elif path.name=='numeric.h5':
            # Failed attempts may have an unclosed/incomplete numeric writer.
            complete=path.with_name('result.json')
            if not complete.exists() or not read_json(complete).get('legal'):continue
            values=episode_metric_inputs(path.parent)
            target=target.with_name('metric_inputs.npz');target.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(target,**values)
            loaded=np.load(target)
            assert metrics_from_inputs(**{k:loaded[k] for k in loaded.files})==episode_metrics(path.parent)
        else:continue
        manifest.append(dict(source=str(path),source_sha256=sha256(path),
            published=str(target.relative_to(destination)),published_sha256=sha256(target),bytes=target.stat().st_size))
    atomic_json(destination/'export_manifest.json',dict(files=manifest,
        scope='Every attempted case JSON/trace and compressed logs; native metric inputs extracted without changing values; raw images, full numeric HDF5 and plans remain at listed source paths'))


def initial_pair_error(left,right):
    a,b=(read_json(Path(p)/'paired_initial_values.json') for p in (left,right));errors={}
    for key,x in a['values'].items():
        x=np.asarray(x);y=np.asarray(b['values'][key])
        if key.endswith('pose_w'):
            errors[key+'_position']=float(np.abs(x[:3]-y[:3]).max())
            errors[key+'_quaternion']=float(min(np.abs(x[3:]-y[3:]).max(),np.abs(x[3:]+y[3:]).max()))
        else:errors[key]=float(np.abs(x-y).max())
    return dict(errors=errors,maximum=max(errors.values()),passed=max(errors.values())<=1e-5 and a['legal']==b['legal'],
                scope='Base-relative observable poses, q/qdot, velocities and initial actuator targets; hidden physics state not claimed identical')


def collect(root,stage='final32',roles=None):
    from itertools import combinations
    root=Path(root);reg=read_json(root/'evaluation_registration.json');specs=reg['families'] if stage=='final32' else reg['development']
    roles=roles or reg['configuration'].get('roles',['V','B'])
    out=root/stage;rows=[];pairrows=[];chosen={}
    for index,spec in enumerate(specs):
        for role in roles:
            for attempt in sorted(out.glob(f'family{index:02d}_attempt*')):
                result=attempt/f'{role}_{spec["seed"]}'/'result.json'
                if result.exists() and read_json(result).get('software_complete'):
                    chosen[(spec['family'],role)]=result;break
            p=chosen.get((spec['family'],role));r=read_json(p) if p else {}
            complete=bool(r.get('software_complete'));directory=p.parent if p else None
            metrics=episode_metrics(directory) if directory and r.get('legal') else dict(geometry_observed=False)
            reasons=r.get('reasons',{})
            rows.append(dict(family=spec['family'],seed=spec['seed'],role=role,strict_success=bool(complete and r.get('legal') and r.get('success')),
                software_complete=complete,legal=r.get('legal'),technical_incomplete=not complete,
                steps=r.get('steps'),timeout=bool(reasons.get('timeout')),fall=bool(reasons.get('fall')),
                other_physical_termination=bool(reasons.get('dropped') or reasons.get('hand_far')),
                preaction_collision_rejection=bool(complete and not r.get('legal')),result_path=str(p) if p else None,**metrics))
        for left,right in combinations(roles,2):
            x,y=(chosen.get((spec['family'],role)) for role in (left,right));pairing=None
            if x and y and all((p.parent/'paired_initial_values.json').exists() for p in (x,y)):
                pairing=initial_pair_error(x.parent,y.parent)
            pairrows.append(dict(family=spec['family'],left=left,right=right,left_result=str(x) if x else None,right_result=str(y) if y else None,
                both_software_complete=bool(x and y),both_legal_complete=bool(x and y and read_json(x).get('legal') and read_json(y).get('legal')),initial_pairing=pairing))
    n=len(specs);summary={}
    for role in roles:
        subset=[r for r in rows if r['role']==role];k=sum(r['strict_success'] for r in subset)
        summary[role]=dict(strict_successes=k,raw_denominator=n,rate=k/n,wilson95=wilson(k,n),
            software_complete=sum(r['software_complete'] for r in subset),legal_complete=sum(r['software_complete'] and bool(r['legal']) for r in subset),
            technical_incomplete=sum(r['technical_incomplete'] for r in subset),collision_rejected=sum(r['preaction_collision_rejection'] for r in subset),
            stages={key:sum(bool(r.get(key)) for r in subset) for key in ('held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal','timeout','fall','preaction_collision_rejection')})
    index={(r['family'],r['role']):r for r in rows};contrasts={}
    for left,right in combinations(roles,2):
        aligned=[s['family'] for s in specs if all(index[(s['family'],r)]['software_complete'] and index[(s['family'],r)]['legal'] for r in (left,right))]
        contrasts[left+'-'+right]=paired_interval([index[(f,left)]['strict_success'] for f in aligned],[index[(f,right)]['strict_success'] for f in aligned])
    atomic_json(out/'summary.json',dict(policies=summary,paired=contrasts,initial_pairs=pairrows,
        total_raw_opportunities=n*len(roles),software_complete=sum(r['software_complete'] for r in rows),
        held12_rule='>=2 fingers >0.1N in both physics substeps and >=20mm above median z[24:48] for12 consecutive control ticks, earliest tick47; diagnostic only',
        near_rule='held12 and stage0 native keypoint maximum<=60mm; native15mm gate and cumulative10 subgoal separately reported'))
    write_csv(out/'per_family.csv',rows);return rows,read_json(out/'summary.json')


def report(root):
    root=Path(root).resolve();rows,summary=collect(root)
    evidence=Path('research_docs/evidence')/root.name;evidence.mkdir(exist_ok=True)
    for name in ('data_contract.json','normalization.json','locked_config.json','throughput_profile.json','adaptation_acceptance.json',
                 'live_offline_input_parity.json','preformal_review.json','evaluation_registration.json',
                 'environment.json','software_environment.json','training_source_identity.json'):
        shutil.copy2(root/name,evidence/name)
    for folder,names in [('training',('initialization.json','curves.json','complete.json')),
                         ('final32',('freeze.json','summary.json','per_family.csv','complete.json'))]:
        dest=evidence/folder;dest.mkdir(exist_ok=True)
        for name in names:
            if (root/folder/name).exists():shutil.copy2(root/folder/name,dest/name)
    with (root/'training/updates.jsonl').open('rb') as src,gzip.open(evidence/'training/updates.jsonl.gz','wb') as dst:
        shutil.copyfileobj(src,dst)
    import torch
    saved=torch.load(root/'training/resume.pt',map_location='cpu',weights_only=False,mmap=True)
    coverage=saved['coverage']
    assert int(coverage.min())==60 and int(coverage.max())==60
    records=torch.load(root/'records.pt',map_location='cpu',weights_only=False,mmap=True)
    anchors=[dict(identity=identity,anchor=int(a),successful_update_visits=int(coverage[i]))
             for i,(identity,a) in enumerate((identity,int(a)) for identity,r in records.items()
                 if r['entry']['split']=='train' for a in np.flatnonzero(r['legal']))]
    write_csv(evidence/'training/anchor_coverage.csv',anchors)
    atomic_json(evidence/'training/coverage_summary.json',dict(anchors=len(anchors),
        minimum=int(coverage.min()),maximum=int(coverage.max()),total_visits=int(coverage.sum()),
        successful_optimizer_updates=saved['updates'],validation_anchors_per_epoch=saved['history'][-1]['validation']['anchors'],
        validation_complete_epochs=len(saved['history']),scope='Visits count successful effective-batch optimizer steps; debugging/profiling and padded labels excluded'))
    plot_curves(evidence/'training/curves.json',evidence/'training')
    for stage in ('development','final32'):export_evaluation(root/stage,evidence/stage)
    for owner in sorted(root.glob('*owner*')):
        if not owner.is_dir():continue
        dest=evidence/'owners'/owner.name;dest.mkdir(parents=True,exist_ok=True)
        for name in ('job.json','session.json','evaluation.json','project_job_started.json','project_status.json',
                     'project_complete.json','project_failure.json','project_exit.json','monitor_exit.json'):
            if (owner/name).exists():shutil.copy2(owner/name,dest/name)
        for log in owner.glob('project_stage_*.log'):
            with log.open('rb') as src,gzip.open(dest/(log.name+'.gz'),'wb') as dst:shutil.copyfileobj(src,dst)
    return summary


def plot_curves(source,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history=read_json(source);epochs=[r['epoch'] for r in history]
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    for ax,key,title in zip(axes,(('l1','l1_tac','kl') if 'l1' in history[0]['training'] else ('action_l1','tactile_l1','kl')),('Action L1','Future-force L1','Posterior KL')):
        ax.plot(epochs,[r['training'][key] for r in history],label='Training (posterior)',lw=1.5)
        if key!='kl':ax.plot(epochs,[r['validation'][key] for r in history],label='Validation (prior, predicted force)',lw=1.5)
        ax.axvline(45.5,color='gray',ls='--',lw=1,label='Teacher/prediction switch' if key=='action_l1' else None)
        ax.set(title=title,xlabel='Complete legal-anchor traversal',ylabel='Normalized padded-mean loss' if key!='kl' else 'KL')
        ax.grid(alpha=.2)
        if key=='kl':ax.set_yscale('log')
    axes[0].legend(fontsize=7);fig.suptitle('ViTacFormer Tight-Insertion transfer: seed 0, fixed final epoch 60')
    destination=Path(destination)
    for suffix in ('png','pdf'):fig.savefig(destination/f'learning_curves.{suffix}',dpi=180)
    plt.close(fig)


def report_readout(root):
    root=Path(root).resolve();rows,summary=collect(root)
    collect(root,'aggregation_development',roles=['old','author'])
    collect(root,'development',roles=['first','last','B'])
    evidence=Path('research_docs/evidence')/root.name;evidence.mkdir(parents=True,exist_ok=True)
    for folder,names in [('',('evaluation_registration.json','environment.json','common_initialization.json','training_preregistration.json','physical_command_acceptance.json','pipeline_owner.json','pipeline_complete.json','pipeline_binding.json','pipeline_amendment_before_results.json','physical_batch_amendment.json','raw_source_protection_audit.json','source_extractions.json','upstream_changes.patch','training_audit.json','evaluation_audit.json','developer_failure_audit.json','closure_audit.json','publication_scope.json')),
        ('data',('data_contract.json','normalization.json','prepare_complete.json','raw_timestamp_acceptance.json','live_offline_input_parity.json','native_author_parity.json','decoder_gradients.json','aggregation_acceptance.json','small_acceptance_complete.json'))]:
        for name in names:
            source=root/folder/name
            if source.exists():
                target=evidence/folder/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    for role in ('first','last'):
        dest=evidence/role;dest.mkdir(exist_ok=True)
        for name in ('locked_config.json','throughput_profile.json','training_session_binding.json'):
            shutil.copy2(root/role/name,dest/name)
        training=dest/'training';training.mkdir(exist_ok=True)
        for name in ('initialization.json','curves.json','complete.json','lr_mass.json'):
            shutil.copy2(root/role/'training'/name,training/name)
        with (root/role/'training/updates.jsonl').open('rb') as src,gzip.open(training/'updates.jsonl.gz','wb') as dst:shutil.copyfileobj(src,dst)
        import torch
        saved=torch.load(root/role/'training/resume.pt',map_location='cpu',weights_only=False,mmap=True)
        coverage=saved['coverage'];assert int(coverage.min())==int(coverage.max())==60
        records=torch.load(root/'data/records.pt',map_location='cpu',weights_only=False,mmap=True)
        anchors=[dict(identity=identity,anchor=int(a),successful_update_visits=int(coverage[i])) for i,(identity,a) in enumerate((identity,int(a)) for identity,r in records.items() if r['entry']['split']=='train' for a in np.flatnonzero(r['legal']))]
        write_csv(training/'anchor_coverage.csv',anchors)
        atomic_json(training/'coverage_summary.json',dict(anchors=len(anchors),minimum=int(coverage.min()),maximum=int(coverage.max()),total_visits=int(coverage.sum()),successful_optimizer_updates=saved['updates'],validation_epochs=len(saved['history'])))
        plot_curves(training/'curves.json',training)
        for tail in (root/role/'training').glob('discarded_tail_*.json'):shutil.copy2(tail,training/tail.name)
        for name in ('interruption01.json','interruption_resolution.json','restore.json'):
            source=root/role/'training'/name
            if source.exists():shutil.copy2(source,training/name)
    for stage in ('aggregation_development','development','final32'):export_evaluation(root/stage,evidence/stage)
    for owner in sorted((root/'owners').iterdir()):
        dest=evidence/'owners'/owner.name;dest.mkdir(parents=True,exist_ok=True)
        for source in owner.glob('*.json'):shutil.copy2(source,dest/source.name)
        for source in owner.glob('*.log'):
            with source.open('rb') as src,gzip.open(dest/(source.name+'.gz'),'wb') as dst:shutil.copyfileobj(src,dst)
    for source in (root/'data').glob('author_real_blocks_*.npz'):shutil.copy2(source,evidence/'data'/source.name)
    for source in root.glob('*.py'):shutil.copy2(source,evidence/source.name)
    return summary
