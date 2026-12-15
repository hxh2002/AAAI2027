import hashlib

import numpy as np
import pytest

from cdgauge_v5 import metrics as metrics_module
from cdgauge_v5.metrics import feature_metrics, load_feature_bundle, recall_at_k


def dense_recall_oracle(generated, reference, k):
    distances = np.linalg.norm(generated[:, None, :] - generated[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    radii = np.sort(distances, axis=1)[:, k - 1]
    cross = np.linalg.norm(reference[:, None, :] - generated[None, :, :], axis=2)
    return float(np.any(cross <= radii[None, :], axis=1).mean())


@pytest.mark.parametrize('generated,reference,expected,old_expected', [
    ([0., 10.], [4., 4.1, 100.], 2 / 3, 1 / 3),
    ([0., .1], [1., 10., 20.], 0., 1 / 3),
])
def test_recall_uses_generated_balls_not_reference_coverage(generated, reference, expected, old_expected):
    generated = np.asarray(generated)[:, None]
    reference = np.asarray(reference)[:, None]
    distances = np.abs(reference - reference.T)
    np.fill_diagonal(distances, np.inf)
    old_coverage = (np.abs(reference - generated.T).min(axis=1) <= distances.min(axis=1)).mean()
    assert old_coverage == pytest.approx(old_expected)
    assert recall_at_k(generated, reference, k=1, chunk=1) == pytest.approx(expected)


@pytest.mark.parametrize('k', [1, 3, 12])
@pytest.mark.parametrize('chunk', [1, 4, 13, 64])
def test_chunked_recall_matches_dense_oracle(k, chunk):
    rng = np.random.default_rng(23)
    generated = rng.normal(size=(13, 4))
    reference = rng.normal(size=(17, 4)) + .5
    assert recall_at_k(generated, reference, k=k, chunk=chunk) == dense_recall_oracle(generated, reference, k)


def test_internal_knn_and_cross_distances_are_row_chunked(monkeypatch):
    rng = np.random.default_rng(24)
    generated, reference = rng.normal(size=(13, 3)), rng.normal(size=(17, 3))
    calls = []
    original = metrics_module.cdist

    def checked_cdist(left, right, **kwargs):
        assert len(left) <= 4
        assert len(right) == len(generated)
        assert kwargs['metric'] == 'euclidean'
        calls.append((len(left), len(right)))
        return original(left, right, **kwargs)

    monkeypatch.setattr(metrics_module, 'cdist', checked_cdist)
    assert recall_at_k(generated, reference, k=3, chunk=4) == dense_recall_oracle(generated, reference, 3)
    assert len(calls) == 9  # Four generated self-kNN blocks and five reference blocks.


def test_self_exclusion_closed_balls_and_reference_need_not_exceed_k():
    generated = np.array([[0.], [2.], [5.]])
    np.testing.assert_array_equal(metrics_module._generated_radii(generated, 1, 2), [2., 2., 3.])
    np.testing.assert_array_equal(metrics_module._generated_radii(generated, 2, 2), [5., 3., 5.])
    assert recall_at_k(generated, [[8.]], k=1, chunk=2) == 1.0
    assert recall_at_k(generated, [[9.]], k=1, chunk=2) == 0.0
    assert recall_at_k(generated, [[9.]], k=2, chunk=2) == 1.0


def test_duplicate_rows_remain_neighbors_when_self_is_excluded():
    generated = np.array([[0.], [0.], [2.]])
    np.testing.assert_array_equal(metrics_module._generated_radii(generated, 1, 2), [0., 0., 2.])
    np.testing.assert_array_equal(metrics_module._generated_radii(generated, 2, 2), [2., 2., 2.])


def test_coverage_can_come_from_a_non_nearest_generated_ball():
    assert recall_at_k([[0.], [.1], [10.]], [[1.]], k=1, chunk=2) == 1.0


@pytest.mark.parametrize('k', [0, -1, 1.5, True, 3, 4])
def test_recall_rejects_invalid_k(k):
    with pytest.raises(ValueError, match='k|generated samples'):
        recall_at_k([[0.], [2.], [5.]], [[1.]], k=k)


def test_single_generated_sample_has_no_other_neighbor():
    with pytest.raises(ValueError, match='more generated samples'):
        recall_at_k([[0.]], [[0.], [1.]], k=1)


@pytest.mark.parametrize('chunk', [0, -1, 1.5, True])
def test_recall_rejects_invalid_chunk(chunk):
    with pytest.raises(ValueError, match='chunk'):
        recall_at_k([[0.], [1.]], [[0.]], k=1, chunk=chunk)


def test_numpy_integer_k_and_chunk():
    assert recall_at_k([[0.], [1.]], [[2.]], k=np.int64(1), chunk=np.int64(1)) == 1.0


def test_identical_features_have_zero_fid_and_full_recall():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(40, 5))
    metrics = feature_metrics(features, features, k=3)
    assert metrics['frechet_distance'] == pytest.approx(0.0, abs=1e-8)
    assert metrics['recall_at_k'] == pytest.approx(1.0)
    assert metrics['paired_feature_distance']['mean'] == 0.0


def test_disjoint_features_have_low_recall():
    rng = np.random.default_rng(1)
    reference = rng.normal(size=(60, 3))
    generated = reference + 100.0
    assert recall_at_k(generated, reference, k=3) == 0.0
    assert feature_metrics(generated, reference, k=3)['frechet_distance'] > 100.0


def test_feature_bundle_hash_and_keys_are_enforced(tmp_path):
    path = tmp_path / 'bundle.npz'
    np.savez(path, generated=np.zeros((4, 2)), reference=np.ones((5, 2)))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    bundle, actual = load_feature_bundle(path, digest)
    assert actual == digest and bundle['generated'].shape == (4, 2)
    with pytest.raises(ValueError, match='sha256 mismatch'):
        load_feature_bundle(path, '0' * 64)
    bad = tmp_path / 'bad.npz'
    np.savez(bad, generated=np.zeros((4, 2)))
    with pytest.raises(ValueError, match='missing arrays'):
        load_feature_bundle(bad, hashlib.sha256(bad.read_bytes()).hexdigest())
