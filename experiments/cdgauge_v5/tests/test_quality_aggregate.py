import json
from pathlib import Path

import numpy as np
import pytest

from cdgauge_v5 import quality_aggregate as aggregate
from cdgauge_v5 import quality_bootstrap as bootstrap
from cdgauge_v5 import quality_e4
from cdgauge_v5.metrics import recall_at_k

PROJECT = Path(__file__).resolve().parents[1]
AGGREGATE_JSON = Path(__file__).resolve().parents[2] / 'cdgauge_v6/data/quality.json'


def test_concatenate_in_seed_order_keeps_the_given_block_order():
    blocks = [
        {'a': np.full((2, 3), 1.0, dtype=np.float32)},
        {'a': np.full((2, 3), 2.0, dtype=np.float32)},
        {'a': np.full((2, 3), 3.0, dtype=np.float32)},
    ]
    merged = aggregate.concatenate_in_seed_order(blocks, names=('a',))['a']
    assert merged.shape == (6, 3)
    np.testing.assert_array_equal(merged[:, 0], [1.0, 1.0, 2.0, 2.0, 3.0, 3.0])

    reordered = aggregate.concatenate_in_seed_order(
        [blocks[2], blocks[0], blocks[1]], names=('a',))['a']
    np.testing.assert_array_equal(reordered[:, 0], [3.0, 3.0, 1.0, 1.0, 2.0, 2.0])

    with pytest.raises(ValueError, match='mismatched dimension'):
        aggregate.concatenate_in_seed_order(
            [blocks[0], {'a': np.full((2, 4), 2.0, dtype=np.float32)}], names=('a',))


def test_reference_consistency_rejects_any_mismatch():
    rng = np.random.default_rng(3)
    features = rng.normal(size=(8, 4)).astype(np.float32)
    labels = np.repeat([0, 1], 4).astype(np.int64)
    entries = [
        {'reference_features': features, 'reference_labels': labels},
        {'reference_features': features.copy(), 'reference_labels': labels.copy()},
    ]
    result = aggregate.verify_reference_consistency(
        entries, feature_dim=4, samples=8, n_classes=2, per_class=4)
    np.testing.assert_array_equal(result['reference_features'], features)

    changed = features.copy()
    changed[0, 0] += 1e-6
    with pytest.raises(ValueError, match='not bit-identical'):
        aggregate.verify_reference_consistency(
            [entries[0], {'reference_features': changed, 'reference_labels': labels}],
            feature_dim=4, samples=8, n_classes=2, per_class=4)

    with pytest.raises(ValueError, match='recorded reference feature hash'):
        aggregate.verify_reference_consistency(
            [{'reference_features': features, 'reference_labels': labels,
              'reference_feature_sha256': '0' * 64},
             {'reference_features': features, 'reference_labels': labels,
              'reference_feature_sha256': '1' * 64}],
            feature_dim=4, samples=8, n_classes=2, per_class=4)

    with pytest.raises(ValueError, match='labels do not match'):
        aggregate.verify_reference_consistency(
            [{'reference_features': features, 'reference_labels': labels[:7]}],
            feature_dim=4, samples=8, n_classes=2, per_class=4)


def _synthetic_bootstrap_inputs(seed=11):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(4), 4).astype(np.int64)
    features = {
        'a': rng.normal(size=(16, 4)),
        'b': rng.normal(size=(16, 4)) * 0.5 + 0.7,
    }
    reference = rng.normal(size=(32, 4))
    stats = {'mu': reference.mean(0), 'sigma': np.cov(reference, rowvar=False)}
    context = bootstrap.make_fid_context(stats, device='cpu')
    generated_distances = {
        name: bootstrap.generated_distance_matrix(values) for name, values in features.items()}
    reference_blocks = {
        name: aggregate.build_reference_blocks(reference, values, device='cpu',
                                               chunk=8, n_per_class=4)
        for name, values in features.items()}
    return features, context, generated_distances, reference_blocks


def test_bootstrap_is_deterministic_and_keeps_paths_paired():
    features, context, generated_distances, reference_blocks = _synthetic_bootstrap_inputs()
    first = aggregate.run_bootstrap(features, context, generated_distances, reference_blocks,
                                    b=5, seed=17, k=2, n_per_class=4, strata=4)
    second = aggregate.run_bootstrap(features, context, generated_distances, reference_blocks,
                                     b=5, seed=17, k=2, n_per_class=4, strata=4)
    assert first['resample_indices_sha256'] == second['resample_indices_sha256']
    assert first['unique_source_samples'] == second['unique_source_samples']
    assert first['failures'] == second['failures'] == []
    for name in features:
        np.testing.assert_array_equal(first['draws'][name]['fid'],
                                      second['draws'][name]['fid'])
        np.testing.assert_array_equal(first['draws'][name]['recall_at_5'],
                                      second['draws'][name]['recall_at_5'])
        assert np.isfinite(first['draws'][name]['fid']).all()
    assert first['unique_source_samples']['samples_per_replicate'] == 16

    different = aggregate.run_bootstrap(features, context, generated_distances, reference_blocks,
                                        b=5, seed=18, k=2, n_per_class=4, strata=4)
    assert different['resample_indices_sha256'] != first['resample_indices_sha256']


def test_coverage_supports_sliced_strata_with_global_indices():
    rng = np.random.default_rng(29)
    generated = rng.normal(size=(16, 4))
    reference = rng.normal(size=(32, 4))
    blocks = aggregate.build_reference_blocks(reference, generated, device='cpu',
                                              chunk=8, n_per_class=4)
    generated_distances = bootstrap.generated_distance_matrix(generated)
    index = np.arange(8, dtype=np.int64)
    radii = bootstrap.generated_radii(generated_distances, index, k=2)
    sliced = aggregate.recall_from_blocks(blocks[:2], radii, index, n_per_class=4)
    expected = recall_at_k(generated[:8], reference, k=2, chunk=5)
    assert sliced == pytest.approx(expected, abs=1e-12)


def test_fid_eigh_matches_scipy_sqrtm_parity_record():
    rng = np.random.default_rng(23)
    reference = rng.normal(size=(120, 16)) + 0.2
    generated = rng.normal(size=(90, 16)) * 1.3 - 0.1
    stats = {'mu': reference.mean(0), 'sigma': np.cov(reference, rowvar=False)}
    context = bootstrap.make_fid_context(stats, device='cpu')
    features = {name: generated for name in quality_e4.DECODED_PATHS}
    estimates = aggregate.point_estimates(features, reference, stats, context, k=3)
    for name in quality_e4.DECODED_PATHS:
        entry = estimates[name]
        assert entry['fid'] == pytest.approx(entry['fid_eigh_3000'], rel=1e-9, abs=1e-9)
        assert entry['fid_eigh_relative_deviation'] <= aggregate.FID_RELATIVE_TOLERANCE
        assert entry['fid_reference_mode'] == 'cleanfid_official_reference_stats'


@pytest.mark.skipif(not AGGREGATE_JSON.is_file(),
                    reason='frozen 3x1000 aggregate report not generated yet')
def test_frozen_aggregate_report_contract():
    report = json.loads(AGGREGATE_JSON.read_text())
    assert report['schema'] == aggregate.SCHEMA
    assert report['status'] == 'completed'
    protocol = report['protocol']
    assert protocol['concatenation_order'] == [20261025, 20261026, 20261027]
    assert protocol['concatenated_samples'] == 3000
    assert protocol['concatenated_shape'] == [3000, 2048]
    assert protocol['B_requested'] == 200
    assert protocol['seed'] == 20261028
    assert protocol['alpha'] == 0.05
    assert protocol['stratification']['strata'] == 30
    assert protocol['stratification']['samples_per_stratum_per_replicate'] == 100
    assert protocol['stratification']['replacement'] is True
    assert 'never resampled' in protocol['reference']

    verification = report['verification']
    assert verification['reference_features_identical_across_seeds'] is True
    assert verification['reference_labels_identical_across_seeds'] is True
    assert verification['generated_labels_identical_across_seeds'] is True
    assert set(verification['concatenated_feature_sha256']) == set(quality_e4.DECODED_PATHS)

    assert set(report['point_estimates']) == set(quality_e4.DECODED_PATHS)
    for name in quality_e4.DECODED_PATHS:
        entry = report['point_estimates'][name]
        assert entry['samples'] == 3000
        assert entry['fid_eigh_relative_deviation'] <= aggregate.FID_RELATIVE_TOLERANCE
        assert entry['recall_absolute_deviation'] <= aggregate.RECALL_ABSOLUTE_TOLERANCE
    assert len(report['per_seed']) == 3

    assert report['fid_alignment']['passed'] is True
    assert report['fid_alignment']['max_relative_deviation'] <= aggregate.FID_RELATIVE_TOLERANCE
    assert report['bootstrap']['successful_replicates'] == 200
    assert report['bootstrap']['failed_replicates'] == 0
    unique = report['bootstrap']['unique_source_samples_per_replicate']
    assert unique['samples_per_replicate'] == 3000
    assert 1 <= unique['min'] <= unique['max'] <= 3000
    counts = report['bootstrap']['unique_source_sample_counts']
    assert len(counts) == 200
    assert min(counts) == unique['min'] and max(counts) == unique['max']

    primary = report['bootstrap']['comparisons']['factory_euler10_minus_field_fp64_dopri5']
    assert primary['role'] == 'primary'
    for metric in ('fid', 'recall_at_5'):
        for field in ('mean', 'sd', 'percentiles', 'fraction_gt_zero', 'crosses_zero', 'draws'):
            assert field in primary[metric]
        assert len(primary[metric]['draws']) == 200
    assert report['interpretation']['primary_comparison'] == \
        'factory_euler10_minus_field_fp64_dopri5'
    assert 'not directly comparable to a 50k-sample FID' in ' '.join(protocol['disclaimers'])
    assert 'not independent training repetitions' in ' '.join(protocol['disclaimers'])
