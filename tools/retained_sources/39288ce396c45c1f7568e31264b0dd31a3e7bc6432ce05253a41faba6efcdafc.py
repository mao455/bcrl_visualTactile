import pathlib,json,copy,time,hashlib
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');src=R/'outputs/visuotactile/run/tight_fork_diagnosis_20261117_01_recovery01/capture';out=R/'outputs/project_archive/20261118/validation/simulation';out.mkdir(exist_ok=False)
p=json.loads((src/'plan.json').read_text());s=json.loads((src/'session.json').read_text());p['pairs']={r:p['pairs'][r+'_baseline'] for r in 'AB'};p['cases']=[p['cases'][1],p['cases'][3]]
for r,c in zip('AB',p['cases']):c.update(role=r,name=r+'_consolidation_startup',video=False,grasp_evaluation_ticks=61,diagnostic_cohort='engineering_startup_only')
p.update(resource_root=str(out),source_sha256={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for folder in ['tools','visuotactile'] for f in (R/folder).rglob('*.py')},evaluation_scope=dict(full_task_evaluation=False,protocol='Two legal paired A/B starts, 61 real control steps each; engineering camera/policy/control/exit acceptance, censored and excluded from research success rates',test_used=False));p.pop('comparison',None);p['batch'].update(lanes=2,vision_microbatch=4)
now=time.time();s.update(resource_policy='bounded_mean_v1',started_utc=now,deadline=now+1200,training_deadline=now+1200,resource_root=str(out),owned_worker_roots=[str(out)],reserve_bytes=12*2**30,authorization='Pure engineering consolidation: two61tick acceptance starts, no training/collection')
s['resources'].update(min_ram_gib=10,min_gpu_free_mib=4096,min_disk_gib=12)
for n,v in [('session.json',s),('plan.json',p),('job.json',dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='evaluate',args=['--output',str(out)])]))]:(out/n).write_text(json.dumps(v,indent=2))
print(out)
