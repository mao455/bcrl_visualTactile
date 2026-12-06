from pathlib import Path
p=Path('tools/tight_machine_review.py');s=p.read_text();needle='def takeover_worker(output,plan):\n';assert s.count(needle)==1
helper='''def targeted_takeover_worker(output, plan):
    """Small registered current-own training captures via the existing consumer."""
    from tools import tight_fresh_batch_run as runner
    from tools.tight_fresh_report import audit_trigger_case
    from visuotactile.adaptive_takeover import profile
    from visuotactile.state_benchmark import dagger_configuration
    from visuotactile.paired_execution import install
    def validate(p):
        registration = read(Path(p['resource_root'])/'registration.json')
        if (registration['plans'].get(output.name) != sha256(output/'plan.json')
                or registration['pairs'] != p['pairs']
                or len({c['opportunity'] for c in p['cases']}) != 1):
            raise ValueError('Registered opportunity, source pairs or frozen plan differs')
        if p.get('stage_takeover_contract') != 'current_targeted_correction_v1' or p.get('test_used') is not False:
            raise ValueError('Explicit finite current-own correction contract required')
        if len(p['cases']) != 2 or p['batch']['lanes'] != 2 or {c['role'] for c in p['cases']} != {'A','B'}:
            raise ValueError('One actual paired A/B training opportunity required')
        family = p['cases'][0]['spec']['family']
        for c in p['cases']:
            source = read(c['source_data']); spec = c['spec']; opportunity = c['opportunity']
            if (opportunity not in ('contact','alignment') or spec['family'] != family
                    or spec['split'] != 'train' or spec['cohort'] != 'dagger_train'
                    or spec['source_identity'] not in source['splits']['train']
                    or source['entries'][spec['source_identity']]['family'] != family
                    or not spec.get('reset_admission')
                    or c['dagger']['trigger'] != profile(opportunity, never_entered_only=opportunity=='alignment')):
                raise ValueError('Own train family, actual layout or causal opportunity differs')
            dagger_configuration(c['dagger'], spec, source)
        for key in ('seed','event_seed','narrow_reset','reset_admission'):
            if p['cases'][0]['spec'][key] != p['cases'][1]['spec'][key]:
                raise ValueError('Paired training reset/noise differs')
    def classify(directory, case, result, p):
        audit = audit_trigger_case(directory,result) if result.get('legal') else None
        return 'targeted_stage_audit.json', 'current_own_'+case['opportunity'], audit
    validate(plan); install(output)
    runner.validate_takeover_plan = validate
    runner.classify_capture = classify
    runner.run(output)


'''
s=s.replace(needle,helper+needle+"    if plan.get('stage_takeover_contract') == 'current_targeted_correction_v1':\n        return targeted_takeover_worker(output, plan)\n")
p.write_text(s)
print('Existing expert takeover entry admits explicit small current-own paired captures')
