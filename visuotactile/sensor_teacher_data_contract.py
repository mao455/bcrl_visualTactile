"""Explicit immutable extension by actually executed sensor-conditioned full experts."""
FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT = 'fresh30_executed_sensor_teacher_extension_v1'

def validate_population(data):
    aggregation=data.get('aggregation',{});original=aggregation.get('original_training_ids',[]);new=aggregation.get('new_training_ids',[])
    affine=data.get('normalization_train_ids',[]);splits=data['splits'];entries=data['entries'];binding=aggregation.get('training_expansion_registry')
    if (aggregation.get('version')!='sensor_teacher_full_aggregate_v1'
            or aggregation.get('selection')!='verified_successful_actual_sensor_conditioned_full_expert_execution'
            or aggregation.get('student_prefix_supervised') is not False
            or len(original)!=110 or len(set(original))!=110 or not new or len(set(new))!=len(new)
            or set(original)&set(new) or splits['train']!=original+new
            or len(affine)!=30 or len(set(affine))!=30 or not set(affine)<=set(original)
            or data.get('normalization_scope')!='unchanged original30 training affine'
            or not binding or binding not in data.get('training_expansion_registries',[])
            or len(data.get('source_data_sha256',''))!=64 or len(data.get('source_statistics_sha256',''))!=64
            or set(entries)!=set(splits['train']+splits['validation'])):
        raise ValueError('Sensor teacher aggregate requires original110, independent actual full demonstrations and fixed original30 affine')
    if any(entries[i].get('trajectory_kind')!='expert_takeover_v1' for i in set(original)-set(affine)):
        raise ValueError('Historical actual takeover identities must remain intact')
    old_families={entries[i]['family'] for i in original+splits['validation']};families=set();seeds=set()
    speed=dict(kind='closed_loop',arm=.5,hand=1.,phase='all',hand_target_cap_rad_s=2.)
    for identity in new:
        entry=entries[identity];family=entry.get('family');seed=entry.get('seed')
        if (entry.get('trajectory_kind')!='full_expert_demonstration_v1'
                or entry.get('teacher_observation_source')!='repaired_rgbd_fk_actor140_v1'
                or entry.get('split')!='train' or entry.get('expert_speed')!=speed
                or entry.get('training_expansion')!=binding or not family or family in old_families or family in families
                or type(seed) is not int or seed in seeds or len(entry.get('source_sha256',''))!=64
                or len(entry.get('initial_configuration_sha256',''))!=64):
            raise ValueError('New full demonstrations require distinct registered train families and actual native execution')
        families.add(family);seeds.add(seed)
