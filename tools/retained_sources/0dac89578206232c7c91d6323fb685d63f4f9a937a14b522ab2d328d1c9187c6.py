import pathlib,subprocess,json,hashlib,shutil
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=pathlib.Path('/tmp/tight-unify-20261118');events=[]
def run(p,*args):
 r=subprocess.run(['git','-C',str(p),*args],text=True,capture_output=True,check=True);events.append({'cwd':str(p),'args':args,'stdout':r.stdout,'stderr':r.stderr});(O/'main_migration.json').write_text(json.dumps(events,indent=2));return r.stdout.strip()
for p,branch,files in [(R,'archive/unify-20261118-original',['research_docs/CHANGELOG.md','research_docs/SESSION_HANDOFF.md']),(R.parent/'bc+rl_RSS_narrow_followup','archive/unify-20261118-state-foundation',['research_docs/STATE_DP_RESULTS.md'])]:
 backup=O/p.name;backup.mkdir(exist_ok=True)
 (backup/'working.patch').write_text(run(p,'diff','--binary'))
 for f in files:shutil.copy2(p/f,backup/pathlib.Path(f).name)
 run(p,'switch','-c',branch);run(p,'add','--',*files);run(p,'commit','-m','Preserve pre-consolidation local research notes (private archive)')
run(R,'switch','feature/tight-state-foundation')
run(R,'merge','--ff-only','origin/feature/tight-state-foundation')
print(run(R,'status','--short'));print(run(R,'log','-1','--oneline'))
