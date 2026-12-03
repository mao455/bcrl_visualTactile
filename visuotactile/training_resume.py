"""Explicit resource-only continuation of a durable complete-epoch checkpoint."""
from pathlib import Path
from .compact import sha256

VERSION='durable_epoch_allocator_recovery_v1'
POLICY={'version':'reclaim_unused_on_low_headroom_v1'}
ALLOWED_SOURCES={'tools/tight_fresh_train.py','visuotactile/training_resume.py',
                 'tools/ab_correction_resume.py','tools/ab_correction_report.py'}


def validate(old,new,binding,checkpoint):
    if binding.get('version')!=VERSION or sha256(checkpoint)!=binding.get('checkpoint_sha256'):
        raise ValueError('Durable runtime recovery identity differs')
    if new.get('cuda_allocator_policy')!=POLICY or old.get('cuda_allocator_policy') not in (None,POLICY):
        raise ValueError('Only explicit unused allocator reclamation may change')
    if old.get('source_sha256')!=binding.get('sources_before') or new.get('source_sha256')!=binding.get('sources_after'):
        raise ValueError('Recovery source manifest differs from reviewed transition')
    before=old['source_sha256'];after=new['source_sha256']
    changed={k for k in set(before)|set(after) if before.get(k)!=after.get(k)}
    if changed-set(binding['approved_source_changes']) or set(binding['approved_source_changes'])-ALLOWED_SOURCES:
        raise ValueError('Unreviewed recovery source change')
    ignored={'source_sha256','cuda_allocator_policy'}
    if {k:v for k,v in old.items() if k not in ignored}!={k:v for k,v in new.items() if k not in ignored}:
        raise ValueError('Recovery cannot change data, model, losses, sampler, schedule or learning budget')
    if not all(Path(k).is_file() and sha256(k)==v for k,v in after.items()):
        raise ValueError('Actual recovery source differs')
    return dict(version=VERSION,checkpoint_sha256=binding['checkpoint_sha256'],source_changes=sorted(changed),
        preserved='Raw parameters, EMA, AdamW moments, RNG, deck cursor and learning budget restored by existing restore_training',
        added_runtime_policy=POLICY,method_change=False)
