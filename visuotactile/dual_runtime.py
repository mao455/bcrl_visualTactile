"""Execution identity is independent of immutable model/training identities."""
LEGACY_RUNTIME = 'proposal_history_v1'
CONTROLLER_RUNTIME = 'issued_receipt_history_v3_sequential_a1a2b'
EVALUATION_DIRECTORY = 'expanded_issued_v3'


def evaluation_runtime(value):
    return value.get('registration', {}).get('controller_runtime', LEGACY_RUNTIME)
