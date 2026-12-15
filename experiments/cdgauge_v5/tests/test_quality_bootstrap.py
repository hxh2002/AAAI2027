import json
from pathlib import Path

import numpy as np
import pytest

from cdgauge_v5 import quality_bootstrap as bootstrap
from cdgauge_v5.metrics import recall_at_k

RUN_DIR = Path(__file__).resolve().parents[1] / 'runs' / '20261025T092451Z-fc2d74d9b192'
BOOTSTRAP_JSON = Path(__file__).resolve().parents[2] / 'cdgauge_v6/data/quality_first_seed.json'


def test_stratified_resample_is_reproducible_and_class_balanced():
    labels = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    first = bootstrap.stratified_resample_indices(
        labels, np.random.default_rng(5), n_per_class=4, n_classes=2)
    second = bootstrap.stratified_resample_indices(
        labels, np.random.default_rng(5), n_per_class=4, n_classes=2)
    np.testing.assert_array_equal(first, second)
    assert len(first) == 8
    np.testing.assert_array_equal(labels[first[:4]], np.zeros(4, dtype=np.int64))
    np.testing.assert_array_equal(labels[first[4:]], np.ones(4, dtype=np.int64))
    assert len(np.unique(first)) < len(first)

    other = bootstrap.stratified_resample_indices(
        labels, np.random.default_rng(6), n_per_class=4, n_classes=2)
    assert not np.array_equal(first, other)


def test_generated_radii_use_kth_other_sample_and_keep_duplicate_copies():
    points = np.asarray([[0.0], [0.5], [0.5]], dtype=np.float64)
    distances = bootstrap.generated_distance_matrix(points)

    radii = bootstrap.generated_radii(distances, np.arange(3), k=1)
    np.testing.assert_allclose(radii, [0.5, 0.0, 0.0])

    # The second and third rows are copies of the same point but are still
    # distinct other samples, so their k=1 radius is 0, not 0.5.
    assert radii[1] == 0.0 and radii[2] == 0.0

    resampled = np.asarray([0, 0, 2], dtype=np.int64)
    radii = bootstrap.generated_radii(distances, resampled, k=1)
    np.testing.assert_allclose(radii, [0.0, 0.0, 0.5])

    with pytest.raises(ValueError, match='k must be'):
        bootstrap.generated_radii(distances, np.arange(3), k=3)


def test_recall_precomputed_matches_dense_oracle_with_duplicates():
    rng = np.random.default_rng(7)
    generated = rng.normal(size=(9, 3))
    reference = rng.normal(size=(37, 3))
    generated_distances = bootstrap.generated_distance_matrix(generated)
    reference_distances = bootstrap.reference_generated_distance_matrix(
        reference, generated, chunk=8)

    index_sets = [
        np.arange(9, dtype=np.int64),
        np.asarray([0, 0, 1, 2, 2, 2, 3, 4, 8], dtype=np.int64),
        np.asarray([8, 8, 8, 8, 8, 0, 1, 2, 3], dtype=np.int64),
    ]
    for indices in index_sets:
        dense = np.linalg.norm(
            generated[indices][:, None, :] - generated[indices][None, :, :], axis=2)
        np.fill_diagonal(dense, np.inf)
        for k in (1, 3, 5):
            expected_radii = np.sort(dense, axis=1)[:, k - 1]
            actual_radii = bootstrap.generated_radii(generated_distances, indices, k=k)
            np.testing.assert_allclose(actual_radii, expected_radii, rtol=1e-12, atol=1e-12)

            expected = recall_at_k(generated[indices], reference, k=k, chunk=5)
            actual = bootstrap.recall_with_precomputed_distances(
                generated_distances, reference_distances, indices, k=k, chunk=7)
            assert actual == pytest.approx(expected, abs=1e-12)


def test_fid_eigh_matches_cleanfid_equivalent_scipy_sqrtm():
    rng = np.random.default_rng(11)
    reference = rng.normal(size=(200, 16)) + 0.3
    stats = {'mu': reference.mean(0), 'sigma': np.cov(reference, rowvar=False)}
    generated = rng.normal(size=(150, 16)) * 1.7 - 0.2

    expected = bootstrap.scipy_fid(generated, stats, feature_dim=16)
    actual = bootstrap.fid_torch_eigh(generated, stats, device='cpu')
    assert actual == pytest.approx(expected, rel=1e-8, abs=1e-8)

    # Rank-deficient covariance from duplicated rows: the eigh identity must
    # still agree with the original scipy sqrtm implementation.
    duplicated = np.repeat(rng.normal(size=(10, 16)), 15, axis=0)
    expected = bootstrap.scipy_fid(duplicated, stats, feature_dim=16)
    actual = bootstrap.fid_torch_eigh(duplicated, stats, device='cpu')
    assert actual == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_summarize_reports_mean_sd_percentiles_and_keeps_failed_draws():
    values = np.arange(1.0, 201.0)
    values[0] = np.nan
    summary = bootstrap.summarize(values, alpha=0.05)
    finite = values[np.isfinite(values)]
    assert summary['n'] == 199
    assert summary['mean'] == pytest.approx(finite.mean())
    assert summary['sd'] == pytest.approx(finite.std(ddof=1))
    low, high = np.percentile(finite, [2.5, 97.5])
    assert summary['percentiles'] == {'2.5': pytest.approx(low), '97.5': pytest.approx(high)}
    assert summary['ci_low'] == pytest.approx(low)
    assert summary['ci_high'] == pytest.approx(high)
    assert summary['draws'][0] is None
    assert len(summary['draws']) == len(values)


def test_compare_draws_uses_signed_difference_and_counts_positive_draws():
    draws = {
        'a': {'fid': np.asarray([3.0, 4.0, 5.0]),
              'recall_at_5': np.asarray([0.3, 0.4, 0.5])},
        'b': {'fid': np.asarray([1.0, 5.0, 2.0]),
              'recall_at_5': np.asarray([0.1, 0.5, 0.2])},
    }
    comparison = bootstrap.compare_draws(draws, 'a', 'b', alpha=0.05)
    assert comparison['direction'] == 'a - b'
    np.testing.assert_allclose(comparison['fid']['draws'], [2.0, -1.0, 3.0])
    assert comparison['fid']['mean'] == pytest.approx(4.0 / 3.0)
    assert comparison['fid']['fraction_gt_zero'] == pytest.approx(2.0 / 3.0)
    np.testing.assert_allclose(comparison['recall_at_5']['draws'], [0.2, -0.1, 0.3])
    assert comparison['recall_at_5']['fraction_gt_zero'] == pytest.approx(2.0 / 3.0)


def test_run_bootstrap_keeps_paths_paired_and_reports_unique_source_counts():
    rng = np.random.default_rng(3)
    labels = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64)
    reference = rng.normal(size=(24, 4))
    stats = {'mu': reference.mean(0), 'sigma': np.cov(reference, rowvar=False)}
    features = {'a': rng.normal(size=(6, 4)), 'b': rng.normal(size=(6, 4))}
    generated_distances = {name: bootstrap.generated_distance_matrix(values)
                           for name, values in features.items()}
    reference_distances = {
        name: bootstrap.reference_generated_distance_matrix(reference, values, chunk=7)
        for name, values in features.items()}
    backend = {'backend': 'torch_linalg_eigh', 'device': 'cpu',
               'context': bootstrap.make_fid_context(stats, device='cpu')}
    result = bootstrap.run_bootstrap(
        features, labels, stats, backend, generated_distances, reference_distances,
        b=6, seed=9, k=2, n_per_class=3, n_classes=2)
    assert result['successful_replicates'] == 6
    assert result['failures'] == []
    assert result['unique_source_samples']['samples_per_replicate'] == 6
    assert 3 <= result['unique_source_samples']['min']
    assert result['unique_source_samples']['max'] <= 6
    for name in features:
        assert np.isfinite(result['draws'][name]['fid']).all()
        assert np.isfinite(result['draws'][name]['recall_at_5']).all()
        assert len(result['draws'][name]['fid']) == 6
    comparison = bootstrap.compare_draws(result['draws'], 'a', 'b')
    assert len(comparison['fid']['draws']) == 6
    assert comparison['fid']['n'] == 6


@pytest.mark.skipif(not BOOTSTRAP_JSON.is_file(), reason='frozen bootstrap report not generated yet')
def test_frozen_bootstrap_report_contract():
    report = json.loads(BOOTSTRAP_JSON.read_text())
    assert report['schema'] == bootstrap.SCHEMA
    protocol = report['protocol']
    assert protocol['B_requested'] == 200
    assert protocol['seed'] == 20261026
    assert protocol['alpha'] == 0.05
    assert protocol['k'] == 5
    assert protocol['stratification']['samples_per_class_per_replicate'] == 100
    assert protocol['stratification']['replacement'] is True
    assert 'never resampled' in protocol['reference']
    assert report['fid_alignment']['passed'] is True
    assert report['fid_alignment']['max_relative_deviation'] <= 1e-6
    assert report['bootstrap']['failed_replicates'] == 0
    assert report['bootstrap']['successful_replicates'] == report['bootstrap']['B_effective'] == 200

    comparison = report['bootstrap']['comparisons']['factory_euler10_minus_field_fp64_dopri5']
    assert comparison['role'] == 'primary'
    for metric in ('fid', 'recall_at_5'):
        entry = comparison[metric]
        for field in ('mean', 'sd', 'percentiles', 'fraction_gt_zero', 'crosses_zero', 'draws'):
            assert field in entry
        assert len(entry['draws']) == 200
    assert report['interpretation']['primary_comparison'] == 'factory_euler10_minus_field_fp64_dopri5'
    assert 'not a significance test' in ' '.join(protocol['disclaimers'])
    assert report['incomplete'] == []
