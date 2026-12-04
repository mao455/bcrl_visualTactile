"""Export existing training receipts only; no learning, inference, or physics."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT = Path('/home/CNS2025331827/docs/bc+rl_RSS')
ROOT = PROJECT / 'outputs/visuotactile/run/ab_next_stage_20261203_01'
OUT = PROJECT / 'research_docs/evidence/ab_next_stage_20261203_01/frontend_adapt12501_report'
OUT.mkdir(exist_ok=True)
rows = []
sources = []
for role in 'AB':
    root = ROOT / f'frontend_adapt12501_local_{role}_e60_attempt01' / role
    paths = [root/'training/validation.jsonl', root/'backend'/role/'training/loss.jsonl', root/'backend'/role/'training/validation.json']
    for p in paths:
        sources.append(dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    frontend = [json.loads(x) for x in paths[0].read_text().splitlines()]
    updates = [json.loads(x) for x in paths[1].read_text().splitlines()]
    validation = json.loads(paths[2].read_text())
    assert len(frontend) == 8 and len(updates) == 10852 and len(validation) == 60
    for row in frontend:
        rows.append(dict(role=role, component='frontend', epoch=row['epoch'], updates=row['updates'],
                         mean_logged_update_loss=row['loss'],
                         validation_arm_rmse_rad=row['validation']['arm_rmse_rad'],
                         validation_hand_rmse_rad=row['validation']['hand_rmse_rad'],
                         validation_scope='original teacher-forced DDIM16 commit12 diagnostic; not deployed cadence'))
    for row in validation:
        group = [x for x in updates if x['epoch'] == row['epoch']]
        rows.append(dict(role=role, component='local_backend', epoch=row['epoch'], updates=row['update'],
                         mean_logged_update_loss=sum(x['loss'] for x in group)/len(group),
                         validation_arm_rmse_rad=row['validation']['all']['arm_rmse_rad'],
                         validation_hand_rmse_rad=row['validation']['all']['hand_rmse_rad'],
                         validation_scope='six fixed validation histories, matched nominal, full controller'))
with (OUT/'training_curves.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
for role, color in [('A', '#2171b5'), ('B', '#d95f0e')]:
    for col, component in enumerate(['frontend', 'local_backend']):
        selected = [r for r in rows if r['role'] == role and r['component'] == component]
        epochs = [r['epoch'] for r in selected]
        axes[0,col].plot(epochs, [r['mean_logged_update_loss'] for r in selected], color=color, label=role)
        axes[1,col].plot(epochs, [r['validation_hand_rmse_rad'] for r in selected], color=color, label=role)
for col, name in enumerate(['Frontend (8 passes)', 'Local backend (60 passes)']):
    axes[0,col].set_title(name)
    axes[0,col].set_ylabel('Mean logged training loss')
    axes[1,col].set_ylabel('Validation hand RMSE (rad)')
    for ax in axes[:,col]:
        ax.set_xlabel('Completed passes'); ax.grid(alpha=.2); ax.legend()
fig.suptitle('frontend_adapt12501: recorded training and conditional validation\nFrontend validation uses legacy commit12; autonomy reported separately', fontsize=11)
fig.savefig(OUT/'training_curves.png', dpi=160)
fig.savefig(OUT/'training_curves.pdf')
plt.close(fig)
(OUT/'training_curves_sources.json').write_text(json.dumps(dict(sources=sources,
    scope='Existing receipts only. Different loss definitions and horizons: do not compare A/B loss magnitudes as success. Frontend conditional validation uses legacy commit12, not deployed K6/K3. Fixed final checkpoints, no best-validation selection.',
    formal_updates=0, new_physics=0), indent=2)+'\n')
print(json.dumps(dict(rows=len(rows), out=str(OUT))))
