"""Legacy source paths must not make A resume depend on another checkout."""
import copy
import hashlib
import json

import h5py
import pytest
import torch

from visuotactile.dual_data import Pool,path
from visuotactile.visual_history_a import objective
from visuotactile.state_image_loss import GeometryObjective,PALM_LOSS_ID


def test_all_retained_metadata_constructs_identical_accepted_geometry():
    pool=Pool();acceptance=json.loads(path(objective.ACCEPTANCE).read_text())
    groups={};count=0
    for identity in pool.ids('train')+pool.ids('validation'):
        with h5py.File(path(pool.manifest['entries'][identity]['path']),'r') as source:
            metadata=json.loads(source.attrs['metadata_json'])
        before=copy.deepcopy(metadata)
        resolved=objective.geometry_metadata(metadata,acceptance)
        assert metadata==before  # Original HDF5/provenance remains immutable.
        for key in ('robot_urdf','object_urdf'):
            assert hashlib.sha256(path(resolved['config']['assets'][key]).read_bytes()).hexdigest()==acceptance['asset_sha256'][key]
        groups.setdefault(json.dumps(metadata['config']['assets'],sort_keys=True),metadata)
        count+=1
    assert count==131
    for metadata in groups.values():
        value=objective.ReachedObjective(metadata)
        assert value.original.hand_geometry.geometry.assets==acceptance['asset_sha256']


def test_relocated_fk_geometry_values_and_gradients_unchanged():
    pool=Pool();tr=pool.trajectory(pool.ids('train')[0]);before=copy.deepcopy(tr.metadata)
    acceptance=json.loads(path(objective.ACCEPTANCE).read_text())
    original=GeometryObjective(tr.metadata,mode=PALM_LOSS_ID,commit=3)
    original.enable_hand_geometry(json.loads(path(objective.LIVE).read_text())['inventory'],acceptance,
        loss_kind='hand_surface_soft_hinge_v1',penetration_tolerance_m=.001,contact_tolerance_m=.002)
    # Same asset suffix under a nonexistent old checkout must resolve locally.
    legacy=copy.deepcopy(tr.metadata)
    for key in ('robot_urdf','object_urdf'):
        value=legacy['config']['assets'][key];suffix=value[value.index('assets/'):]
        legacy['config']['assets'][key]='/nonexistent/historical_checkout/'+suffix
    relocated=objective.ReachedObjective(legacy).original
    q=tr.data['q_reached'][65:67].clone().requires_grad_(True)
    for old,new in zip(original.palm_fk(q),relocated.palm_fk(q)):
        torch.testing.assert_close(old,new,atol=0,rtol=0)
    context=objective.geometry_loss_context(dict(tr.entry,path=str(tr.source)),sampling_profile=objective.profile(commit=3))
    args={k:context[k][65:67] for k in ('object_pose_base','contact_mask','stage')}
    old,_=original.hand_geometry.per_configuration(q,**args)
    new,_=relocated.hand_geometry.per_configuration(q,**args)
    torch.testing.assert_close(old,new,atol=0,rtol=0)
    old_gradient=torch.autograd.grad(old.sum(),q)[0]
    new_gradient=torch.autograd.grad(new.sum(),q)[0]
    torch.testing.assert_close(old_gradient,new_gradient,atol=0,rtol=0)
    assert tr.metadata==before


def test_asset_relocation_rejects_changed_content(tmp_path,monkeypatch):
    monkeypatch.setattr(objective,'ROOT',tmp_path)
    file=tmp_path/'assets/robot.urdf';file.parent.mkdir();file.write_text('changed bytes')
    metadata={'config':{'assets':{'robot_urdf':'/gone/assets/robot.urdf','object_urdf':'unused'}}}
    with pytest.raises(ValueError,match='Geometry asset hash mismatch: robot_urdf'):
        objective.geometry_metadata(metadata,{'asset_sha256':{'robot_urdf':'not-the-accepted-hash'}})
