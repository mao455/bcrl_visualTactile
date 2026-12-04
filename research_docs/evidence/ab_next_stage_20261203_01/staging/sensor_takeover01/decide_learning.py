"""Human-agent decision after the complete actual collection is independently audited."""
import time
from tools.ab_next_stage import ROOT, read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

collection = ROOT / 'sensor_takeover01_attempt01/summary.json'
audit = read(collection)
assert audit['complete'] and audit['all_attempts_reaped'] and len(audit['rows']) == 16
assert audit['admitted_corrections'] > 0 and audit['admitted_ticks'] > 0
previous = ROOT / 'sensor_teacher01_local_audit_v1/summary.json'
assert read(previous)['complete']
path = ROOT / 'sensor_takeover01_learning_decision.json'
assert not path.exists()
atomic_json(path, dict(
    utc=time.time(), proceed=True,
    collection_audit_sha256=sha256(collection),
    previous_autonomous_audit_sha256=sha256(previous),
    actual_collection=audit['summaries'],
    admitted_corrections=audit['admitted_corrections'],
    admitted_ticks=audit['admitted_ticks'],
    rationale='Previous118-pool autonomy remains A2/16 and B1/16, with near60-before15mm the largest common failure stage. This closed collection now demonstrates actual sensor-teacher recovery on student-visited training states. Run one matched center-adapter comparison adding only verified successful actual suffixes; preserve every original118 record and validation6. Recovery is evidence of available training supervision, not proof that the student will improve.',
    learning=dict(epochs=60, checkpoint='comparison_epoch_60.pt',
        train_population=118+audit['admitted_corrections'], validation=6,
        labels='Actual executed target_after_rad only; student prefixes and two queue-flush ticks remain mask0',
        initialization='Same original frozen complete A/B parents and same local-head initialization as previous118 control',
        trainable='Center-distance MLP197-256-256-29 local adapter only',
        frozen='Frontend and inherited backend; original30 action/proprio and geometry affines',
        H_K=dict(A=[24,6],B=[12,3]), ddim=16,
        update_count='Replay exact shuffled decks before launch; data and updates change together, not equal-update control'),
    parallel=dict(max_gpu_owners=2, cpu_geometry_workers=2,
        reuse='124 old geometry/nominal histories only after input and identity checks; new histories independently replayed'),
    autonomous_development='Opened old8 and fresh8 per role, all32 opportunities preserved; same native execution and strict criteria, no expert at deployment',
    time_estimate=dict(learning_minutes=[15,25], development_minutes=[15,25],
        excludes='New visual/nominal cache preparation and shared-resource waits; update with observed throughput'),
    final_test_opened=False, no_candidate_promoted=True,
    source_review='Corrected staged conditional-fit reference to previous118 checkpoint before any fit; original script preserved',
))
print(path)
