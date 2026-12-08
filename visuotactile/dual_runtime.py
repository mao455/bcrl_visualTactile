"""Execution identity is independent of immutable model/training identities."""
LEGACY_RUNTIME = 'proposal_history_v1'
CONTROLLER_RUNTIME = 'issued_receipt_history_v2'
EVALUATION_DIRECTORY = 'expanded_issued_v2'


def evaluation_runtime(value):
    return value.get('registration', {}).get('controller_runtime', LEGACY_RUNTIME)
