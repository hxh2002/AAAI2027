from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _as_features(value, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or not len(array) or not np.isfinite(array).all():
        raise ValueError(f'{name} features must be a nonempty finite 2-D array')
    return array


def load_feature_bundle(path, expected_sha256):
    """Load a frozen feature bundle and verify its file hash.

    The bundle must be an .npz file with `generated` and `reference` arrays.
    Labels are optional.  Nothing is downloaded and no fallback extractor is
    selected if a key or file is missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'feature bundle does not exist: {path}')
    actual = _sha256(path)
    if actual != expected_sha256:
        raise ValueError('feature bundle sha256 mismatch')
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in ('generated', 'reference') if key not in data]
        if missing:
            raise ValueError(f'feature bundle is missing arrays: {missing}')
        bundle = {'generated': _as_features(data['generated'], 'generated'),
                  'reference': _as_features(data['reference'], 'reference')}
        for key in ('generated_labels', 'reference_labels'):
            if key in data:
                bundle[key] = np.asarray(data[key])
    if bundle['generated'].shape[1] != bundle['reference'].shape[1]:
        raise ValueError('generated and reference features must share a dimension')
    return bundle, actual


def frechet_distance(generated, reference):
    generated = _as_features(generated, 'generated')
    reference = _as_features(reference, 'reference')
    if generated.shape[1] != reference.shape[1]:
        raise ValueError('feature dimensions differ')
    mu_g, mu_r = generated.mean(0), reference.mean(0)
    cov_g, cov_r = np.cov(generated, rowvar=False), np.cov(reference, rowvar=False)
    difference = mu_g - mu_r
    covmean = sqrtm(cov_g @ cov_r)
    if np.iscomplexobj(covmean):
        if np.max(np.abs(covmean.imag)) > 1e-6:
            raise ArithmeticError('covariance square root has a non-negligible imaginary part')
        covmean = covmean.real
    value = float(difference @ difference + np.trace(cov_g + cov_r - 2.0 * covmean))
    return max(value, 0.0)


def _generated_radii(generated, k, chunk):
    radii = np.empty(len(generated), dtype=np.float64)
    for start in range(0, len(generated), chunk):
        stop = min(start + chunk, len(generated))
        distances = cdist(generated[start:stop], generated, metric='euclidean')
        distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
        distances.partition(k - 1, axis=1)
        radii[start:stop] = distances[:, k - 1]
    return radii


def recall_at_k(generated, reference, k=5, chunk=512):
    """Fraction of reference points covered by generated-centered kNN balls.

    Each generated point is a ball center with radius equal to its distance to
    its k-th other generated point; self-distance is excluded.  Distances are
    exact Euclidean distances, evaluated in row blocks.
    """
    generated = _as_features(generated, 'generated')
    reference = _as_features(reference, 'reference')
    if generated.shape[1] != reference.shape[1]:
        raise ValueError('feature dimensions differ')
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError('recall k must be a positive integer')
    if len(generated) <= k:
        raise ValueError('recall requires more generated samples than k')
    if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError('recall chunk must be a positive integer')
    radii = _generated_radii(generated, int(k), int(chunk))
    covered = np.zeros(len(reference), dtype=bool)
    for start in range(0, len(reference), int(chunk)):
        stop = min(start + int(chunk), len(reference))
        distances = cdist(reference[start:stop], generated, metric='euclidean')
        covered[start:stop] = (distances <= radii[None, :]).any(axis=1)
    return float(covered.mean())


def paired_feature_distance(generated, reference):
    generated = _as_features(generated, 'generated')
    reference = _as_features(reference, 'reference')
    if generated.shape != reference.shape:
        raise ValueError('paired distance requires identically shaped feature arrays')
    values = np.linalg.norm(generated - reference, axis=1)
    return {'mean': float(values.mean()), 'max': float(values.max()),
            'median': float(np.median(values)), 'samples': int(len(values))}


def feature_metrics(generated, reference, k=5):
    result = {'frechet_distance': frechet_distance(generated, reference),
              'recall_at_k': recall_at_k(generated, reference, k), 'k': int(k),
              'generated_samples': int(len(generated)), 'reference_samples': int(len(reference)),
              'feature_dimension': int(np.asarray(generated).shape[1])}
    if np.asarray(generated).shape == np.asarray(reference).shape:
        result['paired_feature_distance'] = paired_feature_distance(generated, reference)
    return result
