# Local one-off audited organization; production root/run/tmp are never traversed for deletion.
import json,shutil,time,os
from pathlib import Path
import h5py,numpy as np
from visuotactile.compact import sha256
from visuotactile.initial_geometry import inspect
from visuotactile.trial_utils import write_json
root=Path('outputs/visuotactile');ledger=[];moves=[]
log=root/'run/output_cleanup.json'
def save():write_json(log,dict(epoch=time.time(),files=ledger,moves=moves,deleted_bytes=sum(x['bytes'] for x in ledger if x['action']=='deleted')))
def delete(p,reason,evidence=None):
 p=Path(p)
 if not p.exists():return
 row=dict(path=str(p),bytes=p.stat().st_size,sha256=sha256(p),reason=reason,evidence=evidence,action='pending')
 ledger.append(row);save();p.unlink();row['action']='deleted';save()
def move(p,d):
 p,d=Path(p),Path(d)
 if not p.exists():return
 if d.exists():raise FileExistsError(d)
 d.parent.mkdir(parents=True,exist_ok=True);p.rename(d);moves.append(dict(old=str(p),new=str(d)));save()
# Explicit diagnosed native invalid starts; metadata/summaries retained.
for row in json.loads((root/'run/old_data_inventory.json').read_text()):
 if not row.get('initial_geometry',{}).get('valid_box_initialization',True):
  delete(row['path'],'Native object/table/hole overlap; not valid expert training data',row)
# Obsolete image views and movies; essential current demo directories live outside these roots.
for name in ('camera_v3_20261028','camera_v4_close_20261028','rl_experiment_20261028',
             'insertion_dataset_20261028','insertion_triple400_watchoff_20261028'):
 d=root/name
 for p in list(d.rglob('*')):
  if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.mp4','.npy'):
   delete(p,'Obsolete derived preview; authoritative HDF5 or existing numeric diagnostic report retained')
# Preserve two v4 reference episodes; remove obsolete candidate data already documented.
for p in list((root/'camera_v3_20261028').rglob('*.h5')):
 if '_compact/data.h5' in str(p):
  with h5py.File(p) as f:
   evidence=dict(metadata=json.loads(f.attrs['metadata_json']),episodes={k:dict(length=int(g.attrs['length']),complete=bool(g.attrs['complete'])) for k,g in f['episodes'].items()})
  delete(p,'Superseded camera candidate; current v4 acceptance source and final demo retained',evidence)
# Camera lower candidate was fully checked; its complete paired movie/contact sheet and audit survive.
p=root/'tmp/wrist_lower_close17/trajectories.h5'
if p.exists():delete(p,'Lower candidate rejected after full audit and visual comparison; exact128 non-image comparison and complete side-by-side video retained',str(root/'demos/wrist_choice/comparison.json'))
if (root/'tmp/wrist_lower_close17').exists():move(root/'tmp/wrist_lower_close17',root/'run/camera_checks/lower17')
# Actual known incomplete attempts, NOT unknown corruption: read lengths/step IDs and store diagnosis before removal.
for p in [root/'tmp/r931001_1793208438/r931001_1793208438_e01_p000001/data.h5.partial',root/'tmp/r931002_1793208540/r931002_1793208540_e01_p000004/data.h5.partial']:
 if not p.exists():continue
 with h5py.File(p) as f:
  name=next(iter(f['episodes']));g=f['episodes'][name];n=int(g.attrs['length'])
  assert not g.attrs['complete'] and np.array_equal(g['obs/step_id'][:n],np.arange(n))
  evidence=dict(episode=name,committed_steps=n,complete=False,reason='Known earlier worker RNN error or deliberate small benchmark stop; original1.2m batch excluded',metadata=json.loads(f.attrs['metadata_json']))
 delete(p,'Confirmed incomplete old test; not an unknown unreadable file',evidence)
# Keep original valid expert data separated by sensor/protocol, with one authoritative copy.
move(root/'insertion_dataset_20261028',root/'data/legacy_dual_insertion')
move(root/'insertion_triple400_watchoff_20261028',root/'data/legacy_triple_v3')
move(root/'rl_experiment_20261028',root/'data/legacy_expert_experiments')
# Reference/calibration evidence to data; tiny old reports/logs to run.
for name in ('paired17_compact','paired920101_compact'):
 move(root/'camera_v4_close_20261028'/name,root/'data/reference_v4'/name)
# Retain checkpoints and meaningful earlier state/history examples; remove only known obsolete derivative pictures.
for d in list(root.iterdir()):
 if not d.is_dir() or d.name in ('data','demos','run','tmp'):continue
 for p in list(d.rglob('*')):
  if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.mp4'):
   delete(p,'Obsolete preview; numeric reports, checkpoints and source datasets retained')
 has_h5=any(d.rglob('*.h5'));has_checkpoint=any(d.rglob('*.pt')) or any(d.rglob('*.pth'))
 if has_h5:destination=root/'data/legacy_research'/d.name
 elif has_checkpoint:destination=root/'data/checkpoints'/d.name
 else:destination=root/'run/research_evidence'/d.name
 move(d,destination)
# Update actual internal local paths in JSON/MD, preserve original commands/config/reproduction strings.
# Manifest directory paths are relative and unchanged; full source references use this relocation map.
write_json(root/'run/path_relocations.json',dict(moves=moves,note='Old paths in immutable embedded episode provenance are historical; new manifest directory paths are authoritative'))
# Remove empty own temp directories only.
for p in sorted((root/'tmp').rglob('*'),key=lambda p:len(p.parts),reverse=True):
 if p.is_dir() and not any(p.iterdir()):p.rmdir()
save();print(json.dumps(dict(deleted_bytes=sum(x['bytes'] for x in ledger if x['action']=='deleted'),moves=len(moves))))
