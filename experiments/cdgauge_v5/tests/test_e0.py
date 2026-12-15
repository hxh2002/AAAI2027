import json
from pathlib import Path

from cdgauge_v5.runner import validate_history_roots


def test_history_audit_reads_values_from_files(tmp_path):
    census = {
        'scope': 'ledger rows',
        'counts': {'a': 100, 'b': 23},
        'unresolved': 0,
        'total_negative_candidates': 123,
    }
    (tmp_path / 'attribution_census.json').write_text(json.dumps(census))
    scan = {
        'descriptive_only': True,
        'z0_states_archive': {'status': 'missing', 'reason': 'fixture'},
        'field_meta': {'checkpoint_sha256': 'abc'},
        'scheme_negative_rate_table': [
            {'scheme': 'euler/10', 'negative': 7, 'total': 20, 'h': 0.1},
            {'scheme': 'rk4/10', 'negative': 0, 'total': 20, 'h': 0.1},
        ],
        'anchor_check': {'status': 'reproduced'},
        'h_star_interval': {'status': 'located'},
    }
    (tmp_path / 'boundary_scan.json').write_text(json.dumps(scan))

    audit = validate_history_roots({'history_roots': [str(tmp_path)]})
    sources = {Path(item['path']).name: item for item in audit[0]['evidence_sources']}
    assert sources['attribution_census.json']['total_negative_candidates'] == 123
    assert sources['attribution_census.json']['counts_sum'] == 123
    assert sources['attribution_census.json']['counts_consistent'] is True
    assert sources['boundary_scan.json']['negative_total'] == 7
    assert sources['boundary_scan.json']['total_steps'] == 40
    assert sources['boundary_scan.json']['initial_state_provenance']['status'] == 'missing'
    assert sources['boundary_scan.json']['observed_only'] is True


def test_history_audit_reports_missing_artifacts(tmp_path):
    audit = validate_history_roots({'history_roots': [str(tmp_path)]})
    assert audit[0]['status'] == 'missing_recognized_history_artifacts'
    assert audit[0]['evidence_sources'] == []
