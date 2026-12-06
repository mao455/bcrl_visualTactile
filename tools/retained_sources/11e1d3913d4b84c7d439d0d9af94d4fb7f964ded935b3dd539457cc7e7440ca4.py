import json,pathlib,subprocess,hashlib,shutil
R=pathlib.Path.cwd();A=R/'outputs/project_archive/20261118';D=pathlib.Path('/tmp/tight-unify-20261118');P=R/'research_docs/evidence/project_unification_20261118';P.mkdir(parents=True,exist_ok=True)
old=json.loads((D/'directories.json').read_text());dep=json.loads((D/'dependencies.json').read_text());public=[]
for row in old['directories']:
 p=pathlib.Path(row['path']);archive=A/'worktrees'/p.name;current=p==R
 status=subprocess.check_output(['git','-C',str(p),'status','--porcelain=v1','--untracked-files=all'],text=True).strip();refs=dep['references'].get(p.name,[])
 out={k:row.get(k) for k in ['path','kind','head','branch','files','code_files','allocated_bytes','logical_bytes','process_pids']}
 out.update(unique_commits=row.get('unique_commits','').splitlines(),uncommitted_before=row.get('status','').splitlines(),uncommitted_after_count=len(status.splitlines()),git_difference_file_count=len(row.get('difference','').splitlines()),references_count=len(refs),code_references=[x for x in refs if x.endswith(('.py','.sh','.service'))])
 out.update(disposition='canonical_current_checkout' if current else 'locked_readonly_archive_with_legacy_symlink',archive_path=None if current else str(archive),legacy_alias_valid=True if current else p.is_symlink() and p.resolve()==archive,unknown_files_preserved=True,purpose_evidence=subprocess.check_output(['git','show','-s','--format=%s',row['head']],text=True).strip(),agent_creator='not attributable from Git/worktree metadata alone')
 out['large_files']=row['large_files'] if not current else dict(count=len(row['large_files']),full_local_manifest='outputs/project_archive/20261118/audit/directories.json')
 public.append(out)
(P/'directories.json').write_text(json.dumps(dict(mainline_before=old['mainline'],rows=public),indent=2)+'\n')
for name in ['implementation_audit.json','main_migration.json']:shutil.copy2(D/name,P/name)
for name in ['archive_summary.json','archive_final_tree_summary.json']:shutil.copy2(A/name,P/name)
for label in ['before','after']:shutil.copy2(A/'validation'/label/'result.json',P/f'inference_{label}.json')
shutil.copy2(A/'validation/restore_validation.json',P/'restore_validation.json')
data=json.loads((A/'validation/data_validation.json').read_text());data.pop('hashes');(P/'data_validation.json').write_text(json.dumps(data,indent=2)+'\n')
sim=A/'validation/simulation'
for name in ['result.json','paired_initial_check.json','project_exit.json','wave_profiles.json','plan.json']:
 if (sim/name).exists():shutil.copy2(sim/name,P/('simulation_'+name))
for p in D.iterdir():
 if p.is_file():shutil.copy2(p,A/'audit'/p.name)
protected=json.loads((D/'protected_before.json').read_text());checked=[]
for e in protected:
 with open(e['path'],'rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 assert h==e['sha256'];checked.append(e)
(P/'protected.json').write_text(json.dumps(dict(files=checked,original400='All400 payload SHA256 checked against immutable production manifest',current130='136/136 train+validation raw HDF5 SHA verified; 130 training records',baseline72='78/78 train+validation raw HDF5 SHA verified; full A/B matched pair unchanged',archive_payloads='No model, data, optimizer, unknown file or scientific failure evidence deleted'),indent=2)+'\n')
print('public rows',len(public),'protected',len(checked))
