"""Staged preparation only; requires a separate evidence-based collection decision."""
import copy,json,subprocess,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.training_expansion import make_registry,registry_binding

def prepare():
 decision=read(ROOT/'sensor_teacher_collection_decision.json');assert decision['proceed']
 closed=ROOT/'reliable_local_r04_audit_v1/summary.json';d=read(closed);assert d['complete'] and d['all_attempts_reaped']
 assert decision['closed_autonomy_sha256']==sha256(closed)
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:argv=(p/'cmdline').read_bytes().split(b'\0')
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  assert not (b'tools.tight_project' in argv and any(b'ab_next_stage_20261203' in x for x in argv)),p
 seeds=decision['training_seeds'];assert len(seeds)==8 and len(set(seeds))==8
 patterns='|'.join(r'\b'+str(x)+r'\b' for x in seeds)
 query=subprocess.run(['rg','-l','--no-ignore',patterns,'configs','research_docs','outputs/visuotactile/run','--glob','*registration*.json','--glob','plan.json','--glob','*registry*.json','--glob','*reservation*.json'],cwd=PROJECT,capture_output=True,text=True)
 assert query.returncode==1 and not query.stdout,(query.returncode,query.stdout)
 session=read(ROOT/'session.json');assert session['deadline']-time.time()>4*3600
 from scripts.tight_layout_20261116.pilot import displacement
 session['layout']=dict(version='peg_spacing_reset_v1',distance_m=.1,translation_xy_m=displacement(session['domain'],.1).tolist(),hole_unchanged=True)
 sources={r:ROOT/'correction_round04_attempt01/learning_data_attempt02'/r/'state_data/data.json' for r in 'AB'}
 old=PROJECT/'outputs/diagnostics/tight_paired_dagger_20261122_01'
 registry=make_registry('ab20261204_sensor_teacher01',session['domain'],seeds,sources,old/'all_historical_partitions.json',old/'all_frozen_families.json',created_utc=time.time(),reset_layout=session['layout'])
 parent=ROOT/'sensor_teacher_round01_attempt01';parent.mkdir(exist_ok=False)
 atomic_json(parent/'training_expansion_registry.json',registry);binding=registry_binding(parent/'training_expansion_registry.json')
 stage=ROOT/'staging';worker=stage/'sensor_teacher_collection_candidate_v3.py';assert worker.exists()
 gate=read(ROOT/'sensor_teacher_stream_cpu_gate.json');assert gate['passed'] and gate['script_sha256']==sha256(worker)
 wrapper=PROJECT/'tools/ab_sensor_teacher_capture.py';assert not wrapper.exists()
 text='''"""Run one registered sensor-conditioned expert capture worker."""
import argparse,runpy,sys
from pathlib import Path
from tools.ab_next_stage import read
from visuotactile.compact import sha256
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();plan=read(a.output/'plan.json');script=Path(plan['worker_script']);assert sha256(script)==plan['worker_script_sha256'];sys.argv=[str(script),'--output',str(a.output)];runpy.run_path(str(script),run_name='__main__')
'''
 compile(text,str(wrapper),'exec')
 entry=PROJECT/'tools/tight_project.py';original=entry.read_text();assert 'ab_sensor_teacher_capture' not in original
 (parent/'tight_project_before_install.py').write_text(original)
 modified=original.replace('ENTRIES = {\n','ENTRIES = {\n    "ab_sensor_teacher_capture": ("prepare", "tools.ab_sensor_teacher_capture", []),\n');assert modified!=original
 wrapper.write_text(text);entry.write_text(modified)
 source={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))};source[str(worker)]=sha256(worker)
 cases=[]
 from visuotactile.narrow_data import direct_configuration
 for row in registry['families'].values():
  plain=direct_configuration(session['domain'],row['seed']);reset=row['narrow_reset']
  cases.append(dict(identity=f"sensor_teacher_{row['seed']}",family=row['family'],split='train',cohort='fresh',source_identity=row['source_identity'],seed=row['seed'],event_seed=row['seed']+100000,narrow_reset=reset,collision_gate='live_collision_mesh_bounds_v1',training_expansion=binding,initial_configuration_sha256=row['configuration_sha256'],layout=session['layout'],video=False,reset_admission=dict(unshifted_object_xy_m=plain['fixed_start_pose'][:2],object_xy_m=reset['fixed_start_pose'][:2],hole_xy_m=[reset['hole_x_range'][0],reset['hole_y_range'][0]],displacement_xy_m=session['layout']['translation_xy_m'],tolerance_m=1e-5)))
 jobs=[]
 for lane in range(2):
  out=parent/f'collect_{lane}_attempt01';out.mkdir()
  s=copy.deepcopy(session);s.update(resource_root=str(out),owned_worker_roots=[str(out)]);atomic_json(out/'session.json',s)
  plan=dict(kind='sensor_conditioned_executed_teacher_collection_v1',specs=cases[lane::2],registered_train_families=list(registry['families']),training_expansion_registry=binding,source_sha256=source,worker_script=str(worker),worker_script_sha256=sha256(worker),expert_sha256=session['expert_sha256'],final_test_opened=False,utc=time.time(),decision_sha256=sha256(ROOT/'sensor_teacher_collection_decision.json'),teacher='Frozen native teacher, continuous sensor-only actor history from zero reset, original native delay/executor; no A/B autonomy claim',physical_retry=False)
  atomic_json(out/'plan.json',plan)
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'sensor_teacher_01_lane{lane}_attempt01.json';atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(out),stages=[dict(entry='ab_sensor_teacher_capture',args=['--output',str(out)])]))
  jobs.append(dict(lane=lane,root=str(out),job=str(job)))
 atomic_json(parent/'registration.json',dict(utc=time.time(),families=seeds,opportunities=8,training_only=True,final_test_opened=False,exclusion_search=dict(args=query.args,returncode=query.returncode,stdout=query.stdout),decision_sha256=sha256(ROOT/'sensor_teacher_collection_decision.json'),registry=binding,retry_policy=dict(max_preaction_attempts=3,constructor_timeout_s=300,physical_failures_never_retried=True,illegal_never_replaced=True),jobs=jobs,training_not_automatic=True))
 print(json.dumps(jobs))
if __name__=='__main__':prepare()
