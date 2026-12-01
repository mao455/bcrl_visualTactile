"""Verify the published numeric command chain without weights, images or simulator."""
from pathlib import Path
import json
import numpy as np
import torch
from visuotactile.position_control import project_processed_position_targets

root=Path(__file__).resolve().parent
checked=[]
for path in sorted((root/'analysis').glob('*/command_geometry.npz')):
    a=np.load(path);name=path.parent.name
    metadata=next(root.glob('**/'+name+'/metadata.json'))
    m=json.loads(metadata.read_text())
    expected=project_processed_position_targets(torch.tensor(a['raw_slot0_rad']),torch.tensor(a['previous_actuator_rad']),torch.tensor(m['joint_limits_rad'][0]),m['execution_adapter']).numpy()
    assert np.array_equal(a['raw_slot0_rad'],a['selected_rad']),name
    assert np.array_equal(expected,a['projected_rad']),name
    student=a['dagger__control_source']==0
    assert np.array_equal(a['requested_rad'][student],a['projected_rad'][student]),name
    assert np.array_equal(a['applied_rad'][:,None].repeat(2,axis=1),a['actuator_substep_targets_rad']),name
    assert np.array_equal(a['joint_substep_before_rad'][:,0],a['anchor_q_rad']),name
    assert np.array_equal(a['joint_substep_after_rad'][:,1],a['q_after_rad']),name
    assert np.array_equal(a['time_s'],a['time_before_s']),name
    assert np.max(np.abs(a['time_after_s']-a['time_before_s']-1/60))<1e-8,name
    checked.append(dict(episode=name,ticks=len(student),expert_ticks=int((~student).sum())))
assert len(checked)==8
assert sum(x['expert_ticks'] for x in checked)==99
print(json.dumps(dict(passed=True,episodes=checked),indent=2))
