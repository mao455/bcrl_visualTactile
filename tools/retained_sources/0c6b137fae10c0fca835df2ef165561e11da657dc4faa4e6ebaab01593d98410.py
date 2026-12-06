from pathlib import Path
p=Path('tools/tight_paired_collection.py');s=p.read_text();s=s.replace('def pairing_scope(plan, output):','def pairing_scope(plan, output, *, reset_specifications=None):');old="registry = read_registry(plan['training_expansion_registry'])\n    reset_seeds = {configuration_digest(row['narrow_reset']): row['seed']+500000 for row in registry['families'].values()}";new="""if reset_specifications is None:
        registry = read_registry(plan['training_expansion_registry'])
        reset_specifications = list(registry['families'].values())
    else:
        if not plan.get('paired_queue') or not reset_specifications:
            raise ValueError('Explicit registered paired queue resets required')
        if reset_specifications != [c['spec'] for c in plan['cases']]:
            raise ValueError('Queue reset population differs from frozen cases')
    reset_seeds = {}
    for row in reset_specifications:
        key = configuration_digest(row['narrow_reset']); seed = row['seed']+500000
        if key in reset_seeds and reset_seeds[key] != seed:
            raise ValueError('Same reset configuration has inconsistent seed')
        reset_seeds[key] = seed""";assert s.count(old)==1;s=s.replace(old,new);p.write_text(s)
p=Path('tools/tight_machine_review.py');s=p.read_text();old="""        install(output)
        with no_expert_scope(output,plan['batch']['lanes']):run(output)""";new="""        if plan.get('paired_queue'):
            from tools.tight_paired_collection import pairing_scope
            with pairing_scope(plan,output,reset_specifications=[c['spec'] for c in plan['cases']]):
                with no_expert_scope(output,plan['batch']['lanes']):run(output)
        else:
            install(output)
            with no_expert_scope(output,plan['batch']['lanes']):run(output)""";assert s.count(old)==1;s=s.replace(old,new);p.write_text(s)
print('Existing rolling consumer supports explicit frozen development reset specifications')
