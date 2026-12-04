"""Explicit executed sensor-teacher suffixes added to the immutable full118 pool."""
import json
from pathlib import Path
from .compact import sha256
from .sensor_teacher_data_contract import validate_population as validate_full_population
FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT='fresh30_executed_sensor_teacher_takeover_extension_v1'

def validate_population(data):
    a=data.get('aggregation',{});binding=a.get('source_manifest',{})
    path=Path(binding.get('path',''))
    if (not path.is_absolute() or not path.is_file() or sha256(path)!=binding.get('sha256')
            or binding.get('sha256')!=data.get('source_data_sha256')):
        raise ValueError('Sensor takeover extension requires the immutable original full118 manifest')
    parent=json.loads(path.read_text());validate_full_population(parent)
    old=parent['splits']['train'];new=a.get('new_training_ids',[]);registry_binding=a.get('training_expansion_registry')
    if (a.get('version')!='sensor_teacher_takeover_aggregate_v1'
            or a.get('selection')!='verified_successful_executed_sensor_teacher_suffixes'
            or a.get('student_prefix_supervised') is not False
            or len(old)!=118 or a.get('original_training_ids')!=old
            or not new or len(set(new))!=len(new) or set(new)&set(parent['entries'])
            or data['splits']['train']!=old+new
            or data['splits']['validation']!=parent['splits']['validation'] or data['splits'].get('test')
            or data.get('normalization_scope')!='unchanged original30 training affine'
            or data.get('normalization_train_ids')!=parent.get('normalization_train_ids')
            or data.get('normalization_identity')!=parent.get('normalization_identity')
            or data.get('supervision')!=parent.get('supervision')
            or len(data.get('source_statistics_sha256',''))!=64
            or set(data['entries'])!=set(parent['entries'])|set(new)
            or any(data['entries'][i]!=e for i,e in parent['entries'].items())
            or not registry_binding or registry_binding not in data.get('training_expansion_registries',[])
            or data['training_expansion_registries']!=parent['training_expansion_registries']+[registry_binding]):
        raise ValueError('Sensor takeover extension must retain every original full demonstration, suffix, validation and affine identity')
    from .training_expansion import read_registry
    registry=read_registry(registry_binding,parent)
    if registry.get('new_training_family_count')!=0 or len(registry.get('revisited_training_families',[]))!=8:
        raise ValueError('This extension requires the eight explicitly registered training revisits')
    seen=set()
    for i in new:
        e=data['entries'][i];family=e.get('family');row=registry['families'].get(family,{})
        if (e.get('trajectory_kind')!='expert_takeover_v1' or e.get('split')!='train'
                or e.get('teacher_observation_source')!='repaired_rgbd_fk_actor140_v1'
                or e.get('training_expansion')!=registry_binding or not row
                or e.get('seed')!=row['seed'] or e.get('source_identity')!=row['source_identity']
                or e.get('initial_configuration_sha256')!=row['configuration_sha256']
                or len(e.get('source_sha256',''))!=64 or e['source_sha256'] in seen
                or type(e.get('length')) is not int or e['length']<1):
            raise ValueError('New labels must be distinct actual sensor-teacher takeover executions from registered train families')
        seen.add(e['source_sha256'])
