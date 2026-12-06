import pathlib,sys,json,os,time,subprocess,signal,traceback
TREE=pathlib.Path(sys.argv[1]);LABEL=sys.argv[2];sys.path.insert(0,str(TREE));os.chdir(TREE)
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');OUT=R/'outputs/project_archive/20261118/validation'/LABEL;OUT.mkdir(parents=True,exist_ok=False)
SRC=R/'outputs/visuotactile/run/tight_fork_diagnosis_20261117_01_recovery01'
s=json.loads((SRC/'session.json').read_text());now=time.time();s.update(resource_policy='bounded_mean_v1',started_utc=now,deadline=now+1200,training_deadline=now+1200,reserve_bytes=12*2**30,resource_root=str(OUT),owned_worker_roots=[str(OUT)],authorization='Consolidation inference-only parity, no updates');s['resources'].update(min_ram_gib=10,min_gpu_free_mib=4096,min_disk_gib=12)
(OUT/'session.json').write_text(json.dumps(s));monitor=subprocess.Popen([sys.executable,'-m','visuotactile.state_resources','--root',str(OUT)],stdout=(OUT/'monitor.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
try:
 import torch
 from visuotactile.gpu_batch_controller import GPUBatchedResidualController
 from visuotactile.state_resources import lease_for
 from visuotactile.precision import state_fp32
 torch.set_num_threads(2);state_fp32();lease=lease_for(OUT,deadline=now+1200)
 meta=json.loads((SRC/'replay_metadata.json').read_text());pairs=json.loads((SRC/'capture/plan.json').read_text())['pairs'];generators=torch.load(SRC/'initial_generators.pt',weights_only=False)
 def cpu(x):
  if torch.is_tensor(x):return x.detach().cpu().clone()
  if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
  return x
 def error(a,b):
  if isinstance(a,dict):return max([error(a[k],b[k]) for k in a]+[0.])
  if a is None:return 0. if b is None else float('inf')
  return float((a.cpu().double()-b.cpu().double()).abs().max())
 outputs={};summary=[]
 for role,selected in [('A',[1,5]),('B',[3,7])]:
  name=role+'_baseline';active=[i in selected for i in range(8)]
  with lease.block():
   c=GPUBatchedResidualController(torch.load(pairs[name]['backend'],map_location='cpu',weights_only=False),meta,None,8,neural_batch=True,scheduler_index_mode='host',vision_microbatch=4)
   for i in selected:c.lanes[i].base.generator.set_state(generators[name][i])
  maximum=0.;rows=[]
  for t in range(25):
   snap=torch.load(SRC/'inputs'/f'{t:03d}.pt',weights_only=False)
   with lease.block(),torch.no_grad():
    out=c.act(snap['packet'],snap['diagnostics'],active,current_features=snap['features'][selected].cuda())
    for i in selected:
     lane=c.lanes[i];values=dict(command=out[i],nominal=lane.nominal,delta=lane.delta,plan=lane.plan,robot=lane.base.last_robot,native=lane.base.memory.native,visual_memory=lane.base.memory.visual,visual_read=lane.visual,rear_state=lane.state,generator=lane.base.generator.get_state())
     maximum=max(maximum,float((out[i].cpu()-snap['command'][i]).abs().max()))
     assert lane.base.memory.next_tick==t+1 and out[i].numel()==29
     rows.append(dict(tick=t,lane=i,values=cpu(values)))
     lane.base.position_previous=(snap['command'][i].clone(),snap['command'][i].clone(),snap['packet']['time_s'][i].clone())
  outputs[role]=rows;summary.append(dict(role=role,ticks=25,lanes=2,recorded_self_command_max_abs=maximum));del c;torch.cuda.empty_cache()
 torch.save(outputs,OUT/'outputs.pt')
 result=dict(tree=str(TREE),roles=summary,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),no_updates=True,resources=lease.memory(),seconds=time.time()-now)
 if LABEL=='after':
  before=torch.load(OUT.parent/'before/outputs.pt',weights_only=False);result['migration_max_abs']=max(error(row['values'],old['values']) for role in 'AB' for row,old in zip(outputs[role],before[role]));assert result['migration_max_abs']<=1e-6
 (OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
except BaseException:
 (OUT/'failure.txt').write_text(traceback.format_exc());raise
finally:
 (OUT/'STOP_MONITOR').touch()
 try:monitor.wait(timeout=20)
 except subprocess.TimeoutExpired:os.killpg(monitor.pid,signal.SIGTERM);monitor.wait(timeout=15)
 (OUT/'owner_exit.json').write_text(json.dumps(dict(monitor_returncode=monitor.returncode,utc=time.time())))
