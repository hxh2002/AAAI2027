"""Paired stratified bootstrap for the frozen E4 quality metrics.

This is read-only post-processing of an existing ``e4_quality_features.npz``
bundle.  It reuses :mod:`cdgauge_v5.quality_e4` for the clean-FID moment
definition and :mod:`cdgauge_v5.metrics` for generated-side recall@5.  No
images are generated, nothing is downloaded, and no original artifact is
modified.

The bootstrap resamples the 1000 generated rows with replacement, stratified
by class (100 draws per class).  The same resampled row indices are used for
every decoded path, so factory/DOPRI5 comparisons stay paired.  The 50000
reference rows are fixed and never resampled.

Recall semantics: for a resampled generated multiset, each row's ball radius
is the distance to its k-th *other* generated row.  Only the row itself is
excluded.  Two rows that are copies of the same original index are distinct
other samples (at distance 0), exactly as in
``metrics.recall_at_k`` evaluated on the resampled array.  Distances are
exact Euclidean distances; no approximate kNN or random projection is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from . import quality_e4
from .metrics import recall_at_k

DEFAULT_B = 200
DEFAULT_SEED = 20261026
N_PER_CLASS = 100
N_CLASSES = 10
ALPHA = 0.05
K = 5
FID_RELATIVE_TOLERANCE = 1e-6
NEGATIVE_EIGENVALUE_TOLERANCE = 1e-8
FID_POINT_ESTIMATE_RELATIVE_TOLERANCE = 1e-9
CPU_FALLBACK_MAX_B = 50
PRIMARY_COMPARISON = ('factory_euler10', 'field_fp64_dopri5')
AUXILIARY_COMPARISONS = (
    ('factory_euler10', 'field_fp64_euler10'),
    ('field_fp64_dopri5', 'field_fp64_dopri5_strict'),
)
DECODED_PATHS = quality_e4.DECODED_PATHS
SCHEMA = 'cdgauge_v5.e4_quality_bootstrap.v1'


def sha256_file(path):
    return quality_e4.sha256_file(path)


def resolve_device(requested):
    import torch

    if requested in (None, 'auto'):
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if str(requested).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable; no silent device fallback')
    return str(requested)


def load_frozen_inputs(run_dir, stats_path):
    """Load and hash-check the frozen bundle, labels, stats and quality report."""
    run_dir = Path(run_dir)
    e4_dir = run_dir / 'e4'
    quality_path = e4_dir / 'e4_quality.json'
    bundle_path = e4_dir / 'e4_quality_features.npz'
    manifest_path = e4_dir / 'e4_quality_features.manifest.json'
    for path in (quality_path, bundle_path, manifest_path, Path(stats_path)):
        if not Path(path).is_file():
            raise FileNotFoundError(f'required frozen input does not exist: {path}')

    quality = json.loads(quality_path.read_text())
    if quality.get('schema') != 'cdgauge_v5.e4_quality.v1':
        raise ValueError(f'unexpected quality report schema: {quality.get("schema")}')
    arrays, bundle_manifest, bundle_sha = quality_e4.load_feature_bundle(bundle_path, manifest_path)
    recorded_bundle = quality['inputs']['feature_bundle']
    if bundle_sha != recorded_bundle['sha256']:
        raise ValueError('feature bundle sha256 differs from e4_quality.json')
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != recorded_bundle['manifest_sha256']:
        raise ValueError('feature manifest sha256 differs from e4_quality.json')

    stats = quality_e4.validate_reference_stats(stats_path)
    recorded_stats = quality['inputs']['reference_stats']
    if stats['sha256'] != recorded_stats['sha256']:
        raise ValueError('reference statistics sha256 differs from e4_quality.json')

    generated_labels = np.asarray(arrays['generated_labels'], dtype=np.int64)
    reference_labels = np.asarray(arrays['reference_labels'], dtype=np.int64)
    reference_features = np.asarray(arrays['reference_features'], dtype=np.float64)
    if reference_features.shape != (quality_e4.CIFAR10_REFERENCE_SAMPLES, quality_e4.FEATURE_DIM):
        raise ValueError('reference feature array has unexpected shape')
    counts = np.bincount(reference_labels, minlength=N_CLASSES)
    if not np.array_equal(counts, np.full(N_CLASSES, 5000)):
        raise ValueError('reference labels are not the balanced official CIFAR-10 train split')
    label_counts = np.bincount(generated_labels, minlength=N_CLASSES)
    if not np.array_equal(label_counts, np.full(N_CLASSES, N_PER_CLASS)):
        raise ValueError(f'generated labels are not {N_PER_CLASS} per class: {label_counts.tolist()}')

    features = {}
    feature_hashes = {}
    for name in DECODED_PATHS:
        key = f'{name}_features'
        if key not in arrays:
            raise ValueError(f'feature bundle is missing {key!r}')
        values = np.asarray(arrays[key], dtype=np.float64)
        if values.shape != (len(generated_labels), quality_e4.FEATURE_DIM):
            raise ValueError(f'generated feature array {name!r} has unexpected shape')
        if not np.isfinite(values).all():
            raise ValueError(f'generated feature array {name!r} contains non-finite values')
        if len(generated_labels) != N_PER_CLASS * N_CLASSES:
            raise ValueError('generated sample count is not the frozen 1000')
        recorded_hash = quality['generated'][name]['feature_sha256']
        if bundle_manifest['arrays'][key]['array_sha256'] != recorded_hash:
            raise ValueError(f'generated feature hash for {name!r} differs from e4_quality.json')
        features[name] = values
        feature_hashes[name] = recorded_hash

    inputs = {
        'run_dir': str(run_dir.resolve()),
        'quality_report': {'path': str(quality_path.resolve()), 'sha256': sha256_file(quality_path)},
        'feature_bundle': {'path': str(Path(bundle_path).resolve()), 'sha256': bundle_sha,
                           'bytes': Path(bundle_path).stat().st_size},
        'feature_manifest': {'path': str(Path(manifest_path).resolve()), 'sha256': manifest_sha},
        'reference_stats': {'path': str(Path(stats_path).resolve()), 'sha256': stats['sha256'],
                            'bytes': Path(stats_path).stat().st_size,
                            'url': quality['inputs']['reference_stats']['url']},
        'feature_sha256': feature_hashes,
        'reference_feature_sha256': quality['reference']['feature_sha256'],
        'reference_labels_sha256': quality['reference']['labels_sha256'],
        'generated_labels_sha256': bundle_manifest['arrays']['generated_labels']['array_sha256'],
    }
    return {'quality': quality, 'stats': stats, 'features': features,
            'generated_labels': generated_labels, 'reference_labels': reference_labels,
            'reference_features': reference_features, 'inputs': inputs}


def code_hashes():
    import cleanfid

    package = Path(__file__).resolve().parent
    files = [package / name for name in ('quality_bootstrap.py', 'quality_e4.py',
                                         'metrics.py', 'core.py')]
    cleanfid_root = Path(cleanfid.__file__).resolve().parent
    files.extend(cleanfid_root / name for name in (
        'fid.py', 'features.py', 'inception_torchscript.py', 'resize.py', 'utils.py',
        'downloads_helper.py'))
    return {str(path): sha256_file(path) for path in files if path.is_file()}


def environment(device):
    import torch
    import torchvision
    import scipy
    import cleanfid

    return {'python': sys.executable, 'python_version': sys.version,
            'platform': platform.platform(), 'numpy': np.__version__,
            'scipy': scipy.__version__, 'torch': torch.__version__,
            'torchvision': torchvision.__version__,
            'cleanfid_path': str(Path(cleanfid.__file__).resolve()),
            'device': str(device),
            'cuda_available': bool(torch.cuda.is_available()),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'torch_num_threads': int(torch.get_num_threads())}


def stratified_resample_indices(labels, rng, n_per_class=N_PER_CLASS, n_classes=N_CLASSES):
    """Draw ``n_per_class`` indices with replacement independently per class."""
    labels = np.asarray(labels)
    blocks = []
    for class_id in range(int(n_classes)):
        members = np.flatnonzero(labels == class_id)
        if len(members) < int(n_per_class):
            raise ValueError(f'class {class_id} has only {len(members)} samples')
        blocks.append(rng.choice(members, size=int(n_per_class), replace=True))
    return np.concatenate(blocks).astype(np.int64, copy=False)


def generated_distance_matrix(generated):
    """Exact pairwise Euclidean distances between generated rows."""
    from scipy.spatial.distance import cdist

    generated = np.asarray(generated, dtype=np.float64)
    return cdist(generated, generated, metric='euclidean')


def reference_generated_distance_matrix(reference, generated, chunk=4096):
    """Exact Euclidean distances from each reference row to each generated row."""
    from scipy.spatial.distance import cdist

    reference = np.asarray(reference, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    distances = np.empty((len(reference), len(generated)), dtype=np.float64)
    for start in range(0, len(reference), int(chunk)):
        stop = min(start + int(chunk), len(reference))
        distances[start:stop] = cdist(reference[start:stop], generated, metric='euclidean')
    return distances


def generated_radii(distances, indices, k=K):
    """k-th other-sample radius per resampled row, excluding only that row itself.

    ``distances`` is the full original generated-by-generated distance matrix.
    Rows selected more than once remain distinct samples: only the diagonal of
    the indexed submatrix is set to infinity.
    """
    distances = np.asarray(distances, dtype=np.float64)
    indices = np.asarray(indices, dtype=np.int64)
    if distances.shape != (distances.shape[0], distances.shape[0]):
        raise ValueError('generated distance matrix must be square')
    submatrix = np.array(distances[np.ix_(indices, indices)], dtype=np.float64, copy=True)
    np.fill_diagonal(submatrix, np.inf)
    if int(k) < 1 or int(k) >= len(indices):
        raise ValueError('k must be in [1, number of resampled rows)')
    return np.partition(submatrix, int(k) - 1, axis=1)[:, int(k) - 1]


def recall_with_precomputed_distances(generated_distances, reference_distances, indices,
                                      k=K, chunk=8192):
    """Generated-side recall@k from fixed distance matrices and a resample index."""
    indices = np.asarray(indices, dtype=np.int64)
    reference_distances = np.asarray(reference_distances, dtype=np.float64)
    if reference_distances.shape[1] != len(generated_distances):
        raise ValueError('reference/generated distance matrices are inconsistent')
    radii = generated_radii(generated_distances, indices, k=k)
    covered = np.zeros(reference_distances.shape[0], dtype=bool)
    for start in range(0, reference_distances.shape[0], int(chunk)):
        stop = min(start + int(chunk), reference_distances.shape[0])
        block = reference_distances[start:stop][:, indices]
        covered[start:stop] = (block <= radii[None, :]).any(axis=1)
    return float(covered.mean())


def make_fid_context(reference_stats, device='cpu'):
    import torch

    torch_device = torch.device(device)
    mu_r = torch.as_tensor(np.asarray(reference_stats['mu'], dtype=np.float64),
                           dtype=torch.float64, device=torch_device)
    sigma_r = torch.as_tensor(np.asarray(reference_stats['sigma'], dtype=np.float64),
                              dtype=torch.float64, device=torch_device)
    return {'mu_r': mu_r, 'sigma_r': sigma_r,
            'trace_r': float(torch.trace(sigma_r).item()), 'device': torch_device}


def fid_torch_eigh_tensor(generated, context):
    """FID via symmetric eigendecompositions in float64.

    Uses ``trace(sqrt(Cg Cr)) = sum(sqrt(eig(Cg^(1/2) Cr Cg^(1/2))))``, which
    is the same principal square root used by clean-fid's scipy ``sqrtm`` for
    PSD covariances.  Tiny negative eigenvalues caused by finite precision
    are clamped at zero only after a strict negativity check.
    """
    import torch

    generated = generated.to(torch.float64)
    if generated.ndim != 2 or len(generated) < 2:
        raise ValueError('generated features must be a 2-D array with >= 2 rows')
    n = generated.shape[0]
    mu_g = generated.mean(dim=0)
    centered = generated - mu_g
    sigma_g = centered.T.matmul(centered) / float(n - 1)

    eigenvalues, eigenvectors = torch.linalg.eigh(sigma_g)
    scale = max(1.0, float(torch.abs(eigenvalues).max().item()))
    if float(eigenvalues.min().item()) < -NEGATIVE_EIGENVALUE_TOLERANCE * scale:
        raise ArithmeticError('generated covariance has a materially negative eigenvalue')
    sigma_g_half = (eigenvectors * torch.sqrt(torch.clamp(eigenvalues, min=0.0))) @ eigenvectors.T

    cross = sigma_g_half.matmul(context['sigma_r']).matmul(sigma_g_half)
    cross = 0.5 * (cross + cross.T)
    cross_eigenvalues, _ = torch.linalg.eigh(cross)
    cross_scale = max(1.0, float(torch.abs(cross_eigenvalues).max().item()))
    if float(cross_eigenvalues.min().item()) < -NEGATIVE_EIGENVALUE_TOLERANCE * cross_scale:
        raise ArithmeticError('covariance square-root product has a materially negative eigenvalue')
    trace_sqrt = torch.sqrt(torch.clamp(cross_eigenvalues, min=0.0)).sum()

    difference = mu_g - context['mu_r']
    value = (difference.dot(difference) + torch.trace(sigma_g) + context['trace_r']
             - 2.0 * trace_sqrt)
    return float(value)


def fid_torch_eigh(generated, reference_stats, device='cpu'):
    return fid_torch_eigh_tensor(
        __import__('torch').as_tensor(np.asarray(generated, dtype=np.float64),
                                      dtype=__import__('torch').float64,
                                      device=__import__('torch').device(device)),
        make_fid_context(reference_stats, device=device))


def scipy_fid(generated, reference_stats, feature_dim=quality_e4.FEATURE_DIM):
    value, mode = quality_e4.frechet_distance_from_features(
        generated, reference_stats=reference_stats, feature_dim=feature_dim)
    if mode != 'cleanfid_official_reference_stats':
        raise ValueError(f'unexpected FID reference mode: {mode}')
    return value


def point_estimates(features, reference_features, stats, quality, k=K):
    estimates = {}
    for name in DECODED_PATHS:
        fid = scipy_fid(features[name], stats)
        recall = recall_at_k(features[name], reference_features, k=k)
        recorded = quality['generated'][name]
        fid_relative = abs(fid - recorded['fid']) / max(abs(recorded['fid']), 1e-12)
        recall_absolute = abs(recall - recorded['recall_at_k'])
        if fid_relative > FID_POINT_ESTIMATE_RELATIVE_TOLERANCE:
            raise ArithmeticError(f'recomputed FID for {name!r} does not reproduce e4_quality.json: '
                                  f'{fid} vs {recorded["fid"]}')
        if recall_absolute > 1e-9:
            raise ArithmeticError(f'recomputed recall for {name!r} does not reproduce e4_quality.json: '
                                  f'{recall} vs {recorded["recall_at_k"]}')
        estimates[name] = {
            'samples': int(len(features[name])),
            'fid': float(fid), 'fid_recorded': float(recorded['fid']),
            'fid_relative_deviation_vs_recorded': float(fid_relative),
            'recall_at_5': float(recall), 'recall_recorded': float(recorded['recall_at_k']),
            'recall_absolute_deviation_vs_recorded': float(recall_absolute),
            'k': int(k),
            'feature_sha256': quality['generated'][name]['feature_sha256'],
        }
    return estimates


def align_fid_backend(features, stats, scipy_values, requested_device,
                      tolerance=FID_RELATIVE_TOLERANCE):
    """Validate the eigh FID path on all 1000 frozen rows before bootstrapping."""
    import torch

    candidates = [requested_device]
    if str(requested_device) != 'cpu':
        candidates.append('cpu')
    attempts = []
    for device in candidates:
        attempt = {'device': str(device)}
        try:
            context = make_fid_context(stats, device=device)
            checks = {}
            for name, values in features.items():
                fast = fid_torch_eigh_tensor(
                    torch.as_tensor(values, dtype=torch.float64,
                                    device=torch.device(device)),
                    context)
                reference = scipy_values[name]
                relative = abs(fast - reference) / max(abs(reference), 1e-12)
                checks[name] = {'scipy_sqrtm': float(reference), 'torch_eigh': float(fast),
                                'relative_deviation': float(relative)}
            maximum = max(item['relative_deviation'] for item in checks.values())
            attempt.update({'checks': checks, 'max_relative_deviation': float(maximum),
                            'passed': bool(maximum <= tolerance)})
            attempts.append(attempt)
            if maximum <= tolerance:
                return {'backend': 'torch_linalg_eigh', 'device': str(device),
                        'passed': True, 'context': context, 'attempts': attempts,
                        'tolerance_relative': float(tolerance),
                        'max_relative_deviation': float(maximum),
                        'checks': checks}
        except Exception as exc:  # pragma: no cover - exercised only on broken backends
            attempt.update({'passed': False, 'error': repr(exc)})
            attempts.append(attempt)
    return {'backend': 'scipy_sqrtm_cpu', 'device': 'cpu', 'passed': False,
            'context': None, 'attempts': attempts, 'tolerance_relative': float(tolerance),
            'max_relative_deviation': None,
            'fallback_reason': 'no torch eigh backend reproduced the frozen point estimates'}


def precompute_distances(features, reference_features, chunk=4096):
    generated_distances = {}
    reference_distances = {}
    for name, values in features.items():
        generated_distances[name] = generated_distance_matrix(values)
        reference_distances[name] = reference_generated_distance_matrix(
            reference_features, values, chunk=chunk)
    return generated_distances, reference_distances


def run_bootstrap(features, labels, stats, fid_backend, generated_distances,
                  reference_distances, b, seed, k=K, n_per_class=N_PER_CLASS,
                  n_classes=N_CLASSES, recall_chunk=8192):
    """Paired, class-stratified bootstrap with replacement over generated rows."""
    import torch

    rng = np.random.default_rng(int(seed))
    names = list(features)
    draws = {name: {'fid': np.full(int(b), np.nan), 'recall_at_5': np.full(int(b), np.nan)}
             for name in names}
    failures = []
    index_hash = hashlib.sha256()
    unique_counts = []
    use_torch = fid_backend['backend'] == 'torch_linalg_eigh'
    if use_torch:
        tensors = {name: torch.as_tensor(values, dtype=torch.float64,
                                         device=fid_backend['device'])
                   for name, values in features.items()}
        context = fid_backend['context']
    for replicate in range(int(b)):
        index = stratified_resample_indices(labels, rng, n_per_class=n_per_class,
                                            n_classes=n_classes)
        index_hash.update(index.astype('<i8').tobytes())
        unique_counts.append(int(np.unique(index).size))
        values = {}
        try:
            if use_torch:
                tensor_index = torch.as_tensor(index, dtype=torch.long,
                                               device=fid_backend['device'])
            for name in names:
                if use_torch:
                    fid = fid_torch_eigh_tensor(tensors[name][tensor_index], context)
                else:
                    fid = scipy_fid(features[name][index], stats)
                recall = recall_with_precomputed_distances(
                    generated_distances[name], reference_distances[name], index,
                    k=k, chunk=recall_chunk)
                values[name] = {'fid': float(fid), 'recall_at_5': float(recall)}
        except Exception as exc:  # pragma: no cover - defensive reporting path
            failures.append({'replicate': int(replicate), 'error': repr(exc)})
            continue
        for name in names:
            draws[name]['fid'][replicate] = values[name]['fid']
            draws[name]['recall_at_5'][replicate] = values[name]['recall_at_5']
    return {'draws': draws, 'failures': failures,
            'successful_replicates': int(b) - len(failures),
            'resample_indices_sha256': index_hash.hexdigest(),
            'unique_source_samples': {
                'mean': float(np.mean(unique_counts)) if unique_counts else None,
                'min': int(min(unique_counts)) if unique_counts else None,
                'max': int(max(unique_counts)) if unique_counts else None,
                'samples_per_replicate': int(n_per_class * n_classes)}}


def summarize(values, alpha=ALPHA):
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if len(finite) < 2:
        raise ValueError('at least two finite bootstrap draws are required')
    low, high = np.percentile(finite, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        'n': int(len(finite)),
        'mean': float(finite.mean()),
        'sd': float(finite.std(ddof=1)),
        'percentiles': {'2.5': float(low), '97.5': float(high)},
        'ci_low': float(low), 'ci_high': float(high),
        'draws': [float(value) if np.isfinite(value) else None for value in array],
    }


def compare_draws(draws, name_a, name_b, alpha=ALPHA):
    fid = np.asarray(draws[name_a]['fid'], dtype=np.float64) - np.asarray(
        draws[name_b]['fid'], dtype=np.float64)
    recall = np.asarray(draws[name_a]['recall_at_5'], dtype=np.float64) - np.asarray(
        draws[name_b]['recall_at_5'], dtype=np.float64)
    finite_fid = fid[np.isfinite(fid)]
    finite_recall = recall[np.isfinite(recall)]
    fid_summary = summarize(fid, alpha=alpha)
    recall_summary = summarize(recall, alpha=alpha)
    fid_summary.update({'fraction_gt_zero': float((finite_fid > 0).mean()),
                        'crosses_zero': bool(fid_summary['ci_low'] <= 0.0 <= fid_summary['ci_high'])})
    recall_summary.update({'fraction_gt_zero': float((finite_recall > 0).mean()),
                           'crosses_zero': bool(recall_summary['ci_low'] <= 0.0
                                                <= recall_summary['ci_high'])})
    return {'direction': f'{name_a} - {name_b}',
            'fid': fid_summary, 'recall_at_5': recall_summary}


def _comparison_role(pair):
    return 'primary' if tuple(pair) == PRIMARY_COMPARISON else 'auxiliary_not_for_significance'


def build_report(run_dir, stats_path, output_path, b=DEFAULT_B, seed=DEFAULT_SEED,
                 alpha=ALPHA, k=K, device=None, recall_chunk=4096,
                 distance_chunk=4096):
    started = time.time()
    loaded = load_frozen_inputs(run_dir, stats_path)
    features = loaded['features']
    quality = loaded['quality']
    stats = loaded['stats']

    requested_device = resolve_device(device)
    estimates_scipy = point_estimates(features, loaded['reference_features'], stats, quality, k=k)
    scipy_values = {name: estimates_scipy[name]['fid'] for name in features}
    alignment = align_fid_backend(features, stats, scipy_values, requested_device)

    incomplete = []
    if alignment['backend'] == 'torch_linalg_eigh':
        effective_b = int(b)
        fid_backend = alignment
    else:
        effective_b = min(int(b), CPU_FALLBACK_MAX_B)
        fid_backend = {'backend': 'scipy_sqrtm_cpu', 'device': 'cpu', 'context': None}
        incomplete.append(
            'torch eigh FID did not reproduce the frozen point estimates within '
            f'{FID_RELATIVE_TOLERANCE:g} relative; used the original scipy sqrtm '
            f'implementation with B reduced from {int(b)} to {effective_b}.')

    generated_distances, reference_distances = precompute_distances(
        features, loaded['reference_features'], chunk=distance_chunk)
    full_index = np.arange(len(loaded['generated_labels']), dtype=np.int64)
    recall_crosscheck = {}
    for name in features:
        value = recall_with_precomputed_distances(
            generated_distances[name], reference_distances[name], full_index, k=k,
            chunk=recall_chunk)
        difference = abs(value - estimates_scipy[name]['recall_at_5'])
        if difference > 1e-12:
            raise ArithmeticError(f'distance-matrix recall for {name!r} does not match metrics.recall_at_k')
        recall_crosscheck[name] = {'distance_matrix_recall': float(value),
                                   'metrics_recall_at_k': estimates_scipy[name]['recall_at_5'],
                                   'absolute_deviation': float(difference)}
    del loaded['reference_features']

    bootstrap = run_bootstrap(
        features, loaded['generated_labels'], stats, fid_backend, generated_distances,
        reference_distances, effective_b, seed, k=k, recall_chunk=recall_chunk)
    draws = bootstrap['draws']

    points = {name: {'fid': estimates_scipy[name]['fid'],
                     'recall_at_5': estimates_scipy[name]['recall_at_5']}
              for name in features}
    per_path = {}
    for name in features:
        per_path[name] = {
            'samples_per_replicate': int(N_PER_CLASS * N_CLASSES),
            'fid': summarize(draws[name]['fid'], alpha=alpha),
            'recall_at_5': summarize(draws[name]['recall_at_5'], alpha=alpha),
        }
        per_path[name]['fid']['point_estimate'] = points[name]['fid']
        per_path[name]['recall_at_5']['point_estimate'] = points[name]['recall_at_5']

    comparisons = {}
    for pair in (PRIMARY_COMPARISON,) + tuple(AUXILIARY_COMPARISONS):
        name_a, name_b = pair
        result = compare_draws(draws, name_a, name_b, alpha=alpha)
        result['role'] = _comparison_role(pair)
        result['fid']['point_difference'] = points[name_a]['fid'] - points[name_b]['fid']
        result['recall_at_5']['point_difference'] = (
            points[name_a]['recall_at_5'] - points[name_b]['recall_at_5'])
        comparisons[f'{name_a}_minus_{name_b}'] = result

    primary_key = f'{PRIMARY_COMPARISON[0]}_minus_{PRIMARY_COMPARISON[1]}'
    primary = comparisons[primary_key]
    interpretation_crosses_zero = {
        'primary_fid': primary['fid']['crosses_zero'],
        'primary_recall_at_5': primary['recall_at_5']['crosses_zero'],
        'primary_fid_direction': ('factory higher (worse) than DOPRI5'
                                  if primary['fid']['point_difference'] > 0
                                  else 'factory lower (better) than DOPRI5'),
        'primary_recall_direction': ('factory higher than DOPRI5'
                                     if primary['recall_at_5']['point_difference'] > 0
                                     else 'factory lower than DOPRI5'),
    }

    failures = bootstrap['failures']
    status = 'completed' if not failures else 'partial'
    report = {
        'schema': SCHEMA,
        'status': status,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'runtime_seconds': float(time.time() - started),
        'protocol': {
            'purpose': 'finite-sample uncertainty of frozen 1000-sample E4 FID and recall@5',
            'B_requested': int(b),
            'B_effective': int(effective_b),
            'seed': int(seed),
            'rng': 'numpy.random.default_rng(seed)',
            'alpha': float(alpha),
            'ci': 'percentile bootstrap interval',
            'percentiles': [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)],
            'percentile_method': 'numpy.percentile linear interpolation',
            'stratification': {
                'by': 'generated CIFAR-10 class label',
                'classes': int(N_CLASSES),
                'samples_per_class_per_replicate': int(N_PER_CLASS),
                'replacement': True,
                'samples_per_replicate': int(N_PER_CLASS * N_CLASSES),
            },
            'pairing': 'the same resampled row indices are used for every decoded path; '
                       'factory and DOPRI5 rows stay paired',
            'reference': 'all 50000 official CIFAR-10 train rows; fixed, never resampled',
            'k': int(k),
            'recall_semantics': 'generated-side recall@k; radius is the distance to the k-th '
                                'other resampled generated row; only that row itself is excluded; '
                                'duplicate rows from the same original index are distinct other '
                                'samples (distance 0), matching metrics.recall_at_k on the '
                                'resampled array; exact Euclidean distances, no approximate kNN',
            'fid': 'clean-fid Frechet distance against the frozen cifar10_clean_train_32.npz '
                   'mu/sigma statistics',
            'fid_backend': fid_backend['backend'],
            'fid_device': fid_backend.get('device'),
            'fid_eigh_identity': 'trace(sqrt(Cg Cr)) = sum(sqrt(eig(Cg^(1/2) Cr Cg^(1/2)))) '
                                 'for PSD covariances',
            'fid_alignment_tolerance_relative': float(FID_RELATIVE_TOLERANCE),
            'fid_negative_eigenvalue_clamp_policy': 'eigenvalues are clamped at zero only after '
                                                    'checking they are not materially negative '
                                                    f'(tolerance {NEGATIVE_EIGENVALUE_TOLERANCE:g} '
                                                    'relative to the largest magnitude)',
            'primary_comparison': f'{PRIMARY_COMPARISON[0]} - {PRIMARY_COMPARISON[1]}',
            'auxiliary_comparisons': [f'{a} - {b}' for a, b in AUXILIARY_COMPARISONS],
            'per_path_summary_interpretation':
                'per-path bootstrap means and percentile intervals describe the with-replacement '
                'resampling distribution, not the sampling distribution of the full-sample point '
                'estimate. FID is nonlinear in the covariance, so duplicate rows inflate the '
                'bootstrap FID level; duplicate rows also shrink recall radii. The inferential '
                'target is the paired difference distribution, in which these effects largely '
                'cancel between paths.',
            'disclaimers': [
                'This quantifies finite-sample uncertainty of FID/recall@5 conditional on the '
                'frozen 1000 features; it is not run-to-run or independent-seed variability.',
                'It is not a significance test; no p-value is reported and percentile intervals '
                'are not adjusted for multiple comparisons.',
                'A 1000-sample FID is a high-variance estimate and is not comparable to a '
                '50k-sample FID.',
                'A difference interval that crosses zero means the frozen data do not establish '
                'a direction of difference; it does not establish equivalence.',
                'Only frozen feature rows are resampled; no images were generated, downloaded or '
                'modified, and no original E4 artifact was changed.',
                'Duplicate rows arise from sampling with replacement and are treated as distinct '
                'other samples in recall, exactly as in the frozen recall definition.',
                'With 1000 draws from 1000 rows, replicates contain roughly 632 unique source '
                'rows; per-path bootstrap FID means are therefore shifted upward and per-path '
                'recall means downward relative to the full-sample point estimates. This is a '
                'property of the requested with-replacement protocol, not a correction applied '
                'to the reported paired differences.',
            ],
        },
        'inputs': loaded['inputs'],
        'code_sha256': code_hashes(),
        'environment': environment(requested_device),
        'point_estimates': estimates_scipy,
        'fid_alignment': {
            'backend': alignment['backend'],
            'device': alignment.get('device'),
            'passed': bool(alignment.get('passed')),
            'tolerance_relative': float(FID_RELATIVE_TOLERANCE),
            'max_relative_deviation': alignment.get('max_relative_deviation'),
            'attempts': alignment.get('attempts'),
            'recall_full_sample_crosscheck': recall_crosscheck,
        },
        'bootstrap': {
            'B_effective': int(effective_b),
            'successful_replicates': int(bootstrap['successful_replicates']),
            'failed_replicates': int(len(failures)),
            'failures': failures,
            'resample_indices_sha256': bootstrap['resample_indices_sha256'],
            'unique_source_samples_per_replicate': bootstrap['unique_source_samples'],
            'per_path': per_path,
            'comparisons': comparisons,
        },
        'interpretation': {
            'primary_comparison': primary_key,
            'primary_fid': {
                'point_difference': primary['fid']['point_difference'],
                'mean_difference': primary['fid']['mean'],
                'sd': primary['fid']['sd'],
                'ci_2.5': primary['fid']['ci_low'],
                'ci_97.5': primary['fid']['ci_high'],
                'fraction_gt_zero': primary['fid']['fraction_gt_zero'],
                'crosses_zero': primary['fid']['crosses_zero'],
            },
            'primary_recall_at_5': {
                'point_difference': primary['recall_at_5']['point_difference'],
                'mean_difference': primary['recall_at_5']['mean'],
                'sd': primary['recall_at_5']['sd'],
                'ci_2.5': primary['recall_at_5']['ci_low'],
                'ci_97.5': primary['recall_at_5']['ci_high'],
                'fraction_gt_zero': primary['recall_at_5']['fraction_gt_zero'],
                'crosses_zero': primary['recall_at_5']['crosses_zero'],
            },
            'crosses_zero': interpretation_crosses_zero,
            'scope': 'finite-sample uncertainty of the frozen 1000-sample metrics; not an '
                     'independent-seed replication and not a substitute for a significance test',
            'per_path_scope': 'per-path bootstrap resampling distributions are biased relative '
                              'to the full-sample point estimates because with-replacement '
                              'duplicates inflate FID and shrink recall radii; only the paired '
                              'difference intervals target the reported comparison',
        },
        'incomplete': incomplete,
        'failures': failures,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json.dumps(report, allow_nan=False)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))
    return output_path, report


def main(argv=None):
    project_root = Path(__file__).resolve().parents[1]
    default_run = project_root / 'runs' / '20261025T092451Z-fc2d74d9b192'
    parser = argparse.ArgumentParser(
        description='Paired stratified bootstrap for frozen E4 FID/recall@5')
    parser.add_argument('--run-dir', default=str(default_run))
    parser.add_argument('--stats',
                        default=str(project_root / 'inputs' / 'quality_cache'
                                    / quality_e4.CIFAR10_STATS_FILENAME))
    parser.add_argument('--output', default=None)
    parser.add_argument('--b', type=int, default=DEFAULT_B)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--alpha', type=float, default=ALPHA)
    parser.add_argument('--k', type=int, default=K)
    parser.add_argument('--device', default=None)
    parser.add_argument('--recall-chunk', type=int, default=4096)
    parser.add_argument('--distance-chunk', type=int, default=4096)
    args = parser.parse_args(argv)
    output = args.output or str(Path(args.run_dir) / 'e4' / 'e4_quality_bootstrap.json')
    path, report = build_report(
        args.run_dir, args.stats, output, b=args.b, seed=args.seed, alpha=args.alpha,
        k=args.k, device=args.device, recall_chunk=args.recall_chunk,
        distance_chunk=args.distance_chunk)
    summary = {
        'output': str(path),
        'status': report['status'],
        'B_effective': report['bootstrap']['B_effective'],
        'fid_backend': report['protocol']['fid_backend'],
        'primary': report['interpretation']['primary_comparison'],
        'primary_fid': report['interpretation']['primary_fid'],
        'primary_recall_at_5': report['interpretation']['primary_recall_at_5'],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
