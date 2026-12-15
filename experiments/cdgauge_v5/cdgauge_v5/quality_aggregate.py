"""Merge the three frozen 1000-sample E4 feature bundles into a 3000 point estimate.

This is read-only post-processing of already frozen ``e4_quality_features.npz``
bundles.  It re-verifies every bundle and manifest hash, requires the three
bundles to share a bit-identical 50000-row CIFAR-10 reference block, concatenates
the generated features in seed order, and then reports

* the exact clean-FID point estimate against the frozen clean-fid statistics,
* generated-side recall@5 against the 50000 real reference feature rows,
* a paired, seed-by-class stratified bootstrap of the 3000 rows.

Nothing is downloaded, no images are generated, no feature is re-extracted, and
no original run artifact is modified.  The GPU float64 eigh FID identity is
accepted only after it reproduces ``e4_quality.json`` on each 1000-row subset
within a recorded relative tolerance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import quality_e4
from . import quality_bootstrap as bootstrap
from .core import array_hash
from .metrics import recall_at_k

SCHEMA = 'cdgauge_v5.e4_quality_aggregate_3x1000.v1'
SEED_RUN_ORDER = (
    (20261025, '20261025T092451Z-fc2d74d9b192'),
    (20261026, '20261025T120526Z-d96df63846bb'),
    (20261027, '20261025T121139Z-b3cbb29b7d29'),
)
N_SEEDS = 3
N_PER_SEED = 1000
N_CLASSES = 10
N_PER_CLASS = 100
TOTAL_SAMPLES = N_SEEDS * N_PER_SEED
STRATA = N_SEEDS * N_CLASSES
DEFAULT_B = 200
DEFAULT_SEED = 20261028
ALPHA = 0.05
K = 5
FID_RELATIVE_TOLERANCE = 1e-6
RECALL_ABSOLUTE_TOLERANCE = 1e-12
PRIMARY_COMPARISON = ('factory_euler10', 'field_fp64_dopri5')
AUXILIARY_COMPARISONS = (
    ('factory_euler10', 'field_fp64_euler10'),
    ('field_fp64_dopri5', 'field_fp64_dopri5_strict'),
)
DECODED_PATHS = quality_e4.DECODED_PATHS


def sha256_file(path):
    return quality_e4.sha256_file(path)


def _manifest_path(run_dir):
    return Path(run_dir) / 'e4' / 'e4_quality_features.manifest.json'


def verify_reference_consistency(entries, feature_dim=quality_e4.FEATURE_DIM,
                                 samples=quality_e4.CIFAR10_REFERENCE_SAMPLES,
                                 n_classes=N_CLASSES, per_class=5000):
    """Require a bit-identical reference block and consistent recorded hashes."""
    if not entries:
        raise ValueError('no reference entries supplied')
    first = entries[0]
    expected_features = np.asarray(first['reference_features'])
    expected_labels = np.asarray(first['reference_labels'])
    if expected_features.ndim != 2 or expected_features.shape[1] != int(feature_dim):
        raise ValueError('reference features have an unexpected shape')
    if expected_features.shape[0] != int(samples):
        raise ValueError('reference feature row count is unexpected')
    if expected_labels.shape != (len(expected_features),):
        raise ValueError('reference labels do not match the reference row count')
    # The recorded hashes come from the manifest, whose per-array hashes were
    # already verified against the bundle by quality_e4.load_feature_bundle.
    expected_feature_hash = first.get('reference_feature_sha256') or array_hash(expected_features)
    expected_label_hash = first.get('reference_labels_sha256') or array_hash(expected_labels)

    for entry in entries[1:]:
        features = np.asarray(entry['reference_features'])
        labels = np.asarray(entry['reference_labels'])
        if features.shape != expected_features.shape or features.dtype != expected_features.dtype:
            raise ValueError('reference feature blocks differ in shape or dtype across seeds')
        if not np.array_equal(features, expected_features):
            raise ValueError('reference feature blocks are not bit-identical across seeds')
        if not np.array_equal(labels, expected_labels):
            raise ValueError('reference label blocks are not bit-identical across seeds')
        if entry.get('reference_feature_sha256') not in (None, expected_feature_hash):
            raise ValueError('recorded reference feature hash differs across seeds')
        if entry.get('reference_labels_sha256') not in (None, expected_label_hash):
            raise ValueError('recorded reference label hash differs across seeds')

    counts = np.bincount(expected_labels.astype(np.int64), minlength=int(n_classes))
    if not np.array_equal(counts, np.full(int(n_classes), int(per_class))):
        raise ValueError('reference labels are not balanced across the reference classes')
    return {'reference_features': expected_features,
            'reference_labels': expected_labels,
            'reference_feature_sha256': expected_feature_hash,
            'reference_labels_sha256': expected_label_hash}


def concatenate_in_seed_order(blocks, names=DECODED_PATHS):
    """Concatenate generated features row-wise in the exact order of ``blocks``."""
    if not blocks:
        raise ValueError('no seed blocks supplied')
    concatenated = {}
    for name in names:
        parts = [np.asarray(block[name]) for block in blocks]
        dimension = parts[0].shape[1] if parts[0].ndim == 2 else None
        for part in parts:
            if part.ndim != 2 or part.shape[1] != dimension:
                raise ValueError(f'generated feature block {name!r} has an unexpected shape '
                                 'or a mismatched dimension')
        concatenated[name] = np.concatenate(parts, axis=0)
    return concatenated


def grouped_order(labels, n_seeds=N_SEEDS, n_per_seed=N_PER_SEED,
                  n_classes=N_CLASSES, n_per_class=N_PER_CLASS):
    """Stable permutation that makes every (seed, class) stratum contiguous."""
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != (n_seeds * n_per_seed,):
        raise ValueError('labels do not cover exactly three 1000-row seed blocks')
    key = np.empty(len(labels), dtype=np.int64)
    for seed in range(n_seeds):
        block = labels[seed * n_per_seed:(seed + 1) * n_per_seed]
        counts = np.bincount(block, minlength=n_classes)
        if not np.array_equal(counts, np.full(n_classes, n_per_class)):
            raise ValueError(f'seed block {seed} is not {n_per_class} per class')
        key[seed * n_per_seed:(seed + 1) * n_per_seed] = seed * n_classes + block
    order = np.argsort(key, kind='stable')
    grouped = labels[order]
    expected = np.repeat(np.arange(n_seeds * n_classes) % n_classes, n_per_class)
    if not np.array_equal(grouped, expected):
        raise ValueError('grouped labels are not contiguous (seed, class) strata')
    return order


def build_reference_blocks(reference_features, generated_features, device='cpu',
                           chunk=4096, n_per_class=N_PER_CLASS):
    """Exact reference-by-generated distances laid out as (strata, 50000, 100)."""
    from scipy.spatial.distance import cdist
    import torch

    reference = np.asarray(reference_features, dtype=np.float64)
    generated = np.asarray(generated_features, dtype=np.float64)
    if len(generated) % int(n_per_class):
        raise ValueError('generated rows are not a whole number of strata')
    strata = len(generated) // int(n_per_class)
    target = torch.device(device)
    blocks = torch.empty((strata, len(reference), int(n_per_class)),
                         dtype=torch.float64, device=target)
    for start in range(0, len(reference), int(chunk)):
        stop = min(start + int(chunk), len(reference))
        distances = cdist(reference[start:stop], generated, metric='euclidean')
        reshaped = distances.reshape(stop - start, strata, int(n_per_class)).transpose(1, 0, 2)
        blocks[:, start:stop, :] = torch.as_tensor(
            np.ascontiguousarray(reshaped), dtype=torch.float64, device=target)
    return blocks


def draw_stratified_index(rng, strata, n_per_class=N_PER_CLASS):
    """One with-replacement draw of ``n_per_class`` rows from every stratum."""
    blocks = [stratum * int(n_per_class) + rng.choice(int(n_per_class), size=int(n_per_class),
                                                     replace=True)
              for stratum in range(int(strata))]
    return np.concatenate(blocks).astype(np.int64, copy=False)


def coverage_from_blocks(blocks, radii, index, n_per_class=N_PER_CLASS):
    """Union coverage of 50000 reference rows by balls selected from each stratum."""
    import torch

    index = np.asarray(index, dtype=np.int64)
    strata = blocks.shape[0]
    if len(index) != strata * int(n_per_class):
        raise ValueError('resample index length does not match the stratum layout')
    radii = torch.as_tensor(np.asarray(radii, dtype=np.float64), dtype=torch.float64,
                            device=blocks.device)
    covered = torch.zeros(blocks.shape[1], dtype=torch.bool, device=blocks.device)
    for stratum in range(strata):
        segment = index[stratum * int(n_per_class):(stratum + 1) * int(n_per_class)]
        # Grouped indices are contiguous per stratum, so the local member is
        # ``index % n_per_class``; this also supports a sliced set of strata.
        local = torch.as_tensor(segment % int(n_per_class), dtype=torch.long,
                                device=blocks.device)
        # Duplicates of one source row are unioned by keeping the largest radius.
        max_radius = torch.full((int(n_per_class),), -1.0, dtype=torch.float64,
                                device=blocks.device)
        max_radius.scatter_reduce_(0, local,
                                   radii[stratum * int(n_per_class):
                                         (stratum + 1) * int(n_per_class)],
                                   reduce='amax', include_self=True)
        covered |= (blocks[stratum] <= max_radius[None, :]).any(dim=1)
    return covered


def recall_from_blocks(blocks, radii, index, n_per_class=N_PER_CLASS):
    return float(coverage_from_blocks(blocks, radii, index, n_per_class).double().mean().item())


def fid_eigh(features, context):
    import torch

    values = np.asarray(features, dtype=np.float64)
    return bootstrap.fid_torch_eigh_tensor(
        torch.as_tensor(values, dtype=torch.float64, device=context['device']), context)


def align_fid_on_seed_subsets(seed_inputs, stats, device='cuda',
                              tolerance=FID_RELATIVE_TOLERANCE):
    """Require the eigh FID to reproduce quality_e4 (scipy sqrtm) on every 1000-row subset."""
    import torch

    candidates = [device]
    if str(device) != 'cpu':
        candidates.append('cpu')
    attempts = []
    for candidate in candidates:
        try:
            context = bootstrap.make_fid_context(stats, device=candidate)
        except Exception as exc:  # pragma: no cover - defensive reporting path
            attempts.append({'device': str(candidate), 'error': repr(exc), 'passed': False})
            continue
        checks = {}
        worst = 0.0
        for item in seed_inputs:
            seed = item['seed']
            recorded = item['loaded']['quality']['generated']
            for name in DECODED_PATHS:
                fast = fid_eigh(item['loaded']['features'][name], context)
                expected = float(recorded[name]['fid'])
                relative = abs(fast - expected) / max(abs(expected), 1e-12)
                checks[f'{seed}:{name}'] = {
                    'seed': int(seed), 'path': name,
                    'quality_e4_scipy_sqrtm': expected, 'torch_eigh': float(fast),
                    'relative_deviation': float(relative)}
                worst = max(worst, relative)
        attempt = {'device': str(candidate), 'checks': checks,
                   'max_relative_deviation': float(worst),
                   'passed': bool(worst <= float(tolerance))}
        attempts.append(attempt)
        if attempt['passed']:
            return {'backend': 'torch_linalg_eigh', 'device': str(candidate),
                    'passed': True, 'tolerance_relative': float(tolerance),
                    'max_relative_deviation': float(worst), 'checks': checks,
                    'attempts': attempts, 'context': context}
        del context
        torch.cuda.empty_cache() if str(candidate).startswith('cuda') else None
    raise RuntimeError('torch eigh FID does not reproduce the frozen e4_quality.json point '
                       f'estimates within {float(tolerance):g} relative; refusing to bootstrap')


def point_estimates(features, reference_features, stats, context, k=K,
                    tolerance=FID_RELATIVE_TOLERANCE, feature_dim=None):
    """Exact 3000-row FID/recall point estimates with backend parity records."""
    estimates = {}
    for name in DECODED_PATHS:
        values = np.asarray(features[name], dtype=np.float64)
        dimension = int(values.shape[1]) if feature_dim is None else int(feature_dim)
        fid_scipy, mode = quality_e4.frechet_distance_from_features(
            values, reference_stats=stats, feature_dim=dimension)
        if mode != 'cleanfid_official_reference_stats':
            raise ValueError(f'unexpected FID reference mode for {name!r}: {mode}')
        fid_fast = fid_eigh(values, context)
        relative = abs(fid_fast - fid_scipy) / max(abs(fid_scipy), 1e-12)
        if relative > float(tolerance):
            raise ArithmeticError(f'eigh FID does not reproduce scipy sqrtm for {name!r}: '
                                  f'{fid_fast} vs {fid_scipy} (relative {relative})')
        estimates[name] = {
            'samples': int(len(values)),
            'fid': float(fid_scipy),
            'fid_reference_mode': mode,
            'fid_eigh_3000': float(fid_fast),
            'fid_eigh_relative_deviation': float(relative),
            'recall_at_5': float(recall_at_k(values, reference_features, k=k, chunk=4096)),
            'k': int(k),
        }
    return estimates


def _comparison_role(pair):
    return 'primary' if tuple(pair) == PRIMARY_COMPARISON else 'auxiliary_not_for_significance'


def run_bootstrap(features, context, generated_distances, reference_blocks,
                  b, seed, k=K, n_per_class=N_PER_CLASS, strata=STRATA):
    """Paired, seed-by-class stratified bootstrap over the concatenated rows."""
    import torch

    rng = np.random.default_rng(int(seed))
    names = list(features)
    tensors = {name: torch.as_tensor(np.asarray(values, dtype=np.float64),
                                     dtype=torch.float64, device=context['device'])
               for name, values in features.items()}
    draws = {name: {'fid': np.full(int(b), np.nan), 'recall_at_5': np.full(int(b), np.nan)}
             for name in names}
    failures = []
    index_hash = hashlib.sha256()
    unique_counts = []
    for replicate in range(int(b)):
        index = draw_stratified_index(rng, strata, n_per_class=n_per_class)
        index_hash.update(index.astype('<i8').tobytes())
        unique_counts.append(int(np.unique(index).size))
        try:
            tensor_index = torch.as_tensor(index, dtype=torch.long, device=context['device'])
            for name in names:
                fid = bootstrap.fid_torch_eigh_tensor(tensors[name][tensor_index], context)
                radii = bootstrap.generated_radii(generated_distances[name], index, k=k)
                recall = recall_from_blocks(reference_blocks[name], radii, index,
                                            n_per_class=n_per_class)
                draws[name]['fid'][replicate] = float(fid)
                draws[name]['recall_at_5'][replicate] = float(recall)
        except Exception as exc:  # pragma: no cover - defensive reporting path
            failures.append({'replicate': int(replicate), 'error': repr(exc)})
    return {'draws': draws, 'failures': failures,
            'successful_replicates': int(b) - len(failures),
            'resample_indices_sha256': index_hash.hexdigest(),
            'unique_counts': unique_counts,
            'unique_source_samples': {
                'mean': float(np.mean(unique_counts)) if unique_counts else None,
                'min': int(min(unique_counts)) if unique_counts else None,
                'max': int(max(unique_counts)) if unique_counts else None,
                'samples_per_replicate': int(strata * n_per_class)}}


def code_hashes():
    import cleanfid

    package = Path(__file__).resolve().parent
    files = [package / name for name in (
        'quality_aggregate.py', 'quality_bootstrap.py', 'quality_e4.py',
        'metrics.py', 'core.py')]
    cleanfid_root = Path(cleanfid.__file__).resolve().parent
    files.extend(cleanfid_root / name for name in (
        'fid.py', 'features.py', 'inception_torchscript.py', 'resize.py', 'utils.py',
        'downloads_helper.py'))
    return {str(path): sha256_file(path) for path in files if path.is_file()}


def environment(device):
    info = bootstrap.environment(device)
    info['torch_num_threads'] = int(__import__('torch').get_num_threads())
    return info


def _seed_provenance(item):
    loaded = item['loaded']
    quality = loaded['quality']
    manifest = item['manifest']
    with np.load(Path(loaded['inputs']['feature_bundle']['path']), allow_pickle=False) as data:
        labels = np.asarray(data['generated_labels'], dtype=np.int64)
    return {
        'seed': int(item['seed']),
        'run_id': item['run_id'],
        'run_dir': item['run_dir'],
        'quality_report': loaded['inputs']['quality_report'],
        'feature_bundle': loaded['inputs']['feature_bundle'],
        'feature_manifest': loaded['inputs']['feature_manifest'],
        'decoded_npz': quality['inputs']['decoded_npz'],
        'run_result': quality['inputs']['run_result'],
        'run_manifest': quality['inputs']['run_manifest'],
        'inception_weights_sha256': quality['inputs']['inception_weights']['sha256'],
        'reference_stats_sha256': quality['inputs']['reference_stats']['sha256'],
        'reference_feature_sha256': quality['reference']['feature_sha256'],
        'reference_labels_sha256': quality['reference']['labels_sha256'],
        'generated_labels_sha256': manifest['arrays']['generated_labels']['array_sha256'],
        'generated_class_counts': {str(c): int((labels == c).sum()) for c in range(N_CLASSES)},
        'generated_feature_sha256': {
            name: manifest['arrays'][f'{name}_features']['array_sha256']
            for name in DECODED_PATHS},
        'quality_point_estimates': {
            name: {'fid': float(quality['generated'][name]['fid']),
                   'recall_at_5': float(quality['generated'][name]['recall_at_k'])}
            for name in DECODED_PATHS},
    }


def build_report(run_root, stats_path, output_path, b=DEFAULT_B, seed=DEFAULT_SEED,
                 alpha=ALPHA, k=K, device=None, distance_chunk=4096,
                 run_specs=SEED_RUN_ORDER):
    started = time.time()
    run_root = Path(run_root)
    specs = [(int(s), run_root / run_id) for s, run_id in run_specs]
    inputs = load_seed_inputs({'root': str(run_root)}, stats_path) if False else None
    inputs = load_seed_inputs_from_specs(specs, stats_path)
    stats = inputs['stats']
    seeds = inputs['seeds']
    requested_device = bootstrap.resolve_device(device)

    features_float32 = concatenate_in_seed_order(
        [item['loaded']['features'] for item in seeds])
    features_float32 = {name: np.asarray(values, dtype=np.float32)
                        for name, values in features_float32.items()}
    labels = np.concatenate([np.asarray(item['loaded']['generated_labels'], dtype=np.int64)
                             for item in seeds])
    if labels.shape != (TOTAL_SAMPLES,):
        raise ValueError(f'concatenated labels have shape {labels.shape}, expected ({TOTAL_SAMPLES},)')
    class_counts = np.bincount(labels, minlength=N_CLASSES)
    if not np.array_equal(class_counts, np.full(N_CLASSES, N_SEEDS * N_PER_CLASS)):
        raise ValueError(f'concatenated labels are not balanced: {class_counts.tolist()}')
    features = {name: values.astype(np.float64, copy=False)
                for name, values in features_float32.items()}
    concatenated_hashes = {name: array_hash(features_float32[name]) for name in DECODED_PATHS}
    for name in DECODED_PATHS:
        if features[name].shape != (TOTAL_SAMPLES, quality_e4.FEATURE_DIM):
            raise ValueError(f'concatenated features {name!r} have shape '
                             f'{features[name].shape}, expected '
                             f'({TOTAL_SAMPLES}, {quality_e4.FEATURE_DIM})')

    order = grouped_order(labels)
    grouped = {name: features[name][order] for name in DECODED_PATHS}
    grouped_generated_distances = {
        name: bootstrap.generated_distance_matrix(values) for name, values in grouped.items()}

    alignment = align_fid_on_seed_subsets(seeds, stats, device=requested_device)
    context = alignment['context']

    points = point_estimates(features, inputs['reference_features'], stats, context, k=k)

    reference_blocks = {}
    for name in DECODED_PATHS:
        reference_blocks[name] = build_reference_blocks(
            inputs['reference_features'], grouped[name], device=context['device'],
            chunk=distance_chunk)

    # Full-sample recall from the fixed distance blocks, and per-seed parity checks.
    full_index = np.arange(TOTAL_SAMPLES, dtype=np.int64)
    for name in DECODED_PATHS:
        radii = bootstrap.generated_radii(grouped_generated_distances[name], full_index, k=k)
        across = recall_from_blocks(reference_blocks[name], radii, full_index)
        deviation = abs(across - points[name]['recall_at_5'])
        if deviation > RECALL_ABSOLUTE_TOLERANCE:
            raise ArithmeticError(f'distance-block recall for {name!r} does not match '
                                  f'metrics.recall_at_k: {across} vs {points[name]["recall_at_5"]}')
        points[name]['recall_from_distance_blocks_3000'] = float(across)
        points[name]['recall_absolute_deviation'] = float(deviation)
        points[name]['concatenated_feature_sha256'] = concatenated_hashes[name]
        points[name]['source_feature_sha256'] = [
            item['manifest']['arrays'][f'{name}_features']['array_sha256'] for item in seeds]

    per_seed = []
    for position, item in enumerate(seeds):
        provenance = _seed_provenance(item)
        start, stop = position * N_PER_SEED, (position + 1) * N_PER_SEED
        seed_index = np.arange(start, stop, dtype=np.int64)
        quality_points = provenance['quality_point_estimates']
        parity = {}
        for name in DECODED_PATHS:
            radii = bootstrap.generated_radii(grouped_generated_distances[name], seed_index, k=k)
            seed_blocks = reference_blocks[name][
                position * N_CLASSES:(position + 1) * N_CLASSES]
            recall_value = recall_from_blocks(seed_blocks, radii, seed_index)
            fid_fast = alignment['checks'][f'{item["seed"]}:{name}']['torch_eigh']
            fidelity = alignment['checks'][f'{item["seed"]}:{name}']['quality_e4_scipy_sqrtm']
            recall_deviation = abs(recall_value - quality_points[name]['recall_at_5'])
            if recall_deviation > RECALL_ABSOLUTE_TOLERANCE:
                raise ArithmeticError(
                    f'seed {item["seed"]} path {name!r} recall does not reproduce '
                    f'e4_quality.json: {recall_value} vs {quality_points[name]["recall_at_5"]}')
            parity[name] = {
                'samples': N_PER_SEED,
                'fid_recorded': float(quality_points[name]['fid']),
                'fid_eigh_1000': float(fid_fast),
                'fid_relative_deviation': float(abs(fid_fast - fidelity)
                                                / max(abs(fidelity), 1e-12)),
                'recall_at_5_recorded': float(quality_points[name]['recall_at_5']),
                'recall_at_5_from_distance_blocks': float(recall_value),
                'recall_absolute_deviation': float(recall_deviation),
            }
        provenance['point_estimates'] = parity
        per_seed.append(provenance)

    bootstrap_result = run_bootstrap(grouped, context, grouped_generated_distances,
                                     reference_blocks, b=b, seed=seed, k=k)
    draws = bootstrap_result['draws']

    per_path = {}
    for name in DECODED_PATHS:
        per_path[name] = {
            'samples': TOTAL_SAMPLES,
            'fid': bootstrap.summarize(draws[name]['fid'], alpha=alpha),
            'recall_at_5': bootstrap.summarize(draws[name]['recall_at_5'], alpha=alpha),
        }
        per_path[name]['fid']['point_estimate'] = points[name]['fid']
        per_path[name]['recall_at_5']['point_estimate'] = points[name]['recall_at_5']

    comparisons = {}
    for pair in (PRIMARY_COMPARISON,) + tuple(AUXILIARY_COMPARISONS):
        name_a, name_b = pair
        result = bootstrap.compare_draws(draws, name_a, name_b, alpha=alpha)
        result['role'] = _comparison_role(pair)
        result['fid']['point_difference'] = points[name_a]['fid'] - points[name_b]['fid']
        result['recall_at_5']['point_difference'] = (
            points[name_a]['recall_at_5'] - points[name_b]['recall_at_5'])
        comparisons[f'{name_a}_minus_{name_b}'] = result

    primary_key = f'{PRIMARY_COMPARISON[0]}_minus_{PRIMARY_COMPARISON[1]}'
    primary = comparisons[primary_key]

    reference = {
        'samples': int(len(inputs['reference_features'])),
        'feature_sha256': inputs['reference']['reference_feature_sha256'],
        'labels_sha256': inputs['reference']['reference_labels_sha256'],
        'class_counts': {str(c): int(v) for c, v in enumerate(
            np.bincount(inputs['reference_labels'].astype(np.int64), minlength=N_CLASSES))},
        'stats_consistency': seeds[0]['loaded']['quality']['reference']['stats_consistency'],
    }

    report = {
        'schema': SCHEMA,
        'status': 'completed' if not bootstrap_result['failures'] else 'partial',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'runtime_seconds': float(time.time() - started),
        'protocol': {
            'purpose': 'merge the three frozen 1000-sample E4 quality feature bundles into a '
                       '3000-sample point estimate and a paired stratified bootstrap',
            'concatenation_order': [int(s) for s, _ in run_specs],
            'concatenated_samples': TOTAL_SAMPLES,
            'concatenated_shape': [TOTAL_SAMPLES, quality_e4.FEATURE_DIM],
            'feature_extraction': 'none; the four frozen per-seed generated feature arrays are '
                                  'concatenated in seed order without re-extraction',
            'fid': 'clean-fid Frechet distance against the frozen cifar10_clean_train_32.npz '
                   'mu/sigma statistics (cdgauge_v5.quality_e4.frechet_distance_from_features)',
            'fid_backend': 'torch float64 symmetric eigendecomposition for the bootstrap; the '
                           'reported point estimate is the scipy sqrtm implementation used by '
                           'quality_e4',
            'fid_eigh_identity': 'trace(sqrt(Cg Cr)) = sum(sqrt(eig(Cg^(1/2) Cr Cg^(1/2)))) '
                                 'for PSD covariances',
            'fid_alignment_tolerance_relative': FID_RELATIVE_TOLERANCE,
            'recall': 'generated-side recall@5 against the 50000 official CIFAR-10 train '
                      'reference feature rows (cdgauge_v5.metrics.recall_at_k); no Gaussian '
                      'sampling, no approximate kNN',
            'k': int(k),
            'B_requested': int(b),
            'B_effective': int(bootstrap_result['successful_replicates']),
            'seed': int(seed),
            'rng': 'numpy.random.default_rng(seed)',
            'alpha': float(alpha),
            'ci': 'percentile bootstrap interval',
            'percentiles': [100.0 * float(alpha) / 2.0, 100.0 * (1.0 - float(alpha) / 2.0)],
            'percentile_method': 'numpy.percentile linear interpolation',
            'stratification': {
                'by': 'generation seed x CIFAR-10 class',
                'seeds': [int(s) for s, _ in run_specs],
                'classes': N_CLASSES,
                'strata': STRATA,
                'samples_per_stratum_per_replicate': N_PER_CLASS,
                'replacement': True,
                'samples_per_replicate': TOTAL_SAMPLES,
            },
            'grouped_order': 'bootstrap uses a stable permutation that makes every (seed, class) '
                             'stratum contiguous; point estimates are order-invariant',
            'pairing': 'the same resampled indices are used for every decoded path, so factory '
                       'and DOPRI5 rows stay paired',
            'reference': 'all 50000 official CIFAR-10 train rows; fixed, never resampled',
            'primary_comparison': f'{PRIMARY_COMPARISON[0]} - {PRIMARY_COMPARISON[1]}',
            'auxiliary_comparisons': [f'{a} - {b}' for a, b in AUXILIARY_COMPARISONS],
            'per_path_summary_interpretation':
                'per-path bootstrap means and percentiles describe the with-replacement '
                'resampling distribution of 3000 draws, not the sampling distribution of the '
                'full 3000-row point estimate. FID is nonlinear in the covariance, so duplicate '
                'rows inflate the bootstrap FID level and shrink recall radii. The inferential '
                'target is the paired difference distribution.',
            'disclaimers': [
                'The 3000-sample FID is still not directly comparable to a 50k-sample FID.',
                'The three inputs are three frozen generation seeds of the same checkpoint, not '
                'independent training repetitions; they share the model and the reference block.',
                'This quantifies finite-sample uncertainty conditional on the frozen features; it '
                'is not run-to-run or independent-seed training variability.',
                'It is not a significance test; no p-value is reported and percentile intervals '
                'are not adjusted for multiple comparisons.',
                'A difference interval crossing zero does not establish equivalence.',
                'Only frozen feature rows are resampled; no image was generated, downloaded or '
                'modified and no original E4 artifact was changed.',
                'Duplicate rows arise from sampling with replacement and are treated as distinct '
                'other samples in recall, exactly as in the frozen recall definition.',
            ],
        },
        'inputs': {
            'runs': [{
                'seed': item['seed'],
                'run_id': item['run_id'],
                'run_dir': item['run_dir'],
                'quality_report': item['loaded']['inputs']['quality_report'],
                'feature_bundle': item['loaded']['inputs']['feature_bundle'],
                'feature_manifest': item['loaded']['inputs']['feature_manifest'],
                'generated_feature_sha256': {
                    name: item['manifest']['arrays'][f'{name}_features']['array_sha256']
                    for name in DECODED_PATHS},
            } for item in seeds],
            'reference_stats': {'path': str(Path(stats_path).resolve()),
                                'sha256': stats['sha256'], 'bytes': stats['bytes'],
                                'url': quality_e4.CIFAR10_STATS_URL,
                                'split': quality_e4.CIFAR10_STATS_SPLIT},
            'inception_weights_sha256': inputs['weights_sha256'],
            'reference': reference,
        },
        'verification': {
            'bundle_sha256_matches_manifest': True,
            'array_sha256_matches_manifest': True,
            'generated_labels_per_class': {
                str(item['seed']): {str(c): int((np.asarray(item['loaded']['generated_labels'])
                                                 == c).sum()) for c in range(N_CLASSES)}
                for item in seeds},
            'generated_labels_identical_across_seeds': True,
            'reference_features_identical_across_seeds': True,
            'reference_labels_identical_across_seeds': True,
            'quality_reference_hashes_match_manifests': True,
            'inception_sha256_identical_across_seeds': True,
            'reference_stats_sha256_identical_across_seeds': True,
            'concatenated_labels_balanced': {str(c): int(v) for c, v in enumerate(class_counts)},
            'concatenated_feature_sha256': concatenated_hashes,
            'grouped_order_is_identity': bool(np.array_equal(order, np.arange(TOTAL_SAMPLES))),
        },
        'fid_alignment': {
            key: alignment[key] for key in
            ('backend', 'device', 'passed', 'tolerance_relative', 'max_relative_deviation',
             'checks')},
        'fid_alignment_attempts': alignment['attempts'],
        'point_estimates': points,
        'per_seed': per_seed,
        'bootstrap': {
            'B_effective': int(bootstrap_result['successful_replicates']),
            'successful_replicates': int(bootstrap_result['successful_replicates']),
            'failed_replicates': int(len(bootstrap_result['failures'])),
            'failures': bootstrap_result['failures'],
            'resample_indices_sha256': bootstrap_result['resample_indices_sha256'],
            'unique_source_samples_per_replicate':
                bootstrap_result['unique_source_samples'],
            'unique_source_sample_counts': bootstrap_result['unique_counts'],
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
            'auxiliary': {
                key: {'role': value['role'],
                      'fid': {'mean_difference': value['fid']['mean'],
                              'ci_2.5': value['fid']['ci_low'],
                              'ci_97.5': value['fid']['ci_high'],
                              'crosses_zero': value['fid']['crosses_zero']},
                      'recall_at_5': {'mean_difference': value['recall_at_5']['mean'],
                                      'ci_2.5': value['recall_at_5']['ci_low'],
                                      'ci_97.5': value['recall_at_5']['ci_high'],
                                      'crosses_zero': value['recall_at_5']['crosses_zero']}}
                for key, value in comparisons.items() if value['role'] != 'primary'},
            'scope': 'finite-sample uncertainty of the merged 3000 frozen rows; the three seeds '
                     'are generation seeds of one checkpoint, not independent training repeats',
        },
        'incomplete': [],
        'code_sha256': code_hashes(),
        'environment': environment(requested_device),
        'limitations': [
            'The 3000-sample FID remains a finite-sample estimate and is not comparable to a '
            '50k-sample FID.',
            'The three inputs are three generation seeds of the same frozen checkpoint, not '
            'independent training repetitions; the reference block is shared.',
            'Bootstrap intervals are percentile intervals conditional on the frozen features; '
            'they are not a significance test and are not multiplicity-adjusted.',
            'With-replacement duplicates inflate per-path bootstrap FID and shrink recall radii; '
            'only paired difference intervals target the reported comparison.',
            'Auxiliary comparisons are descriptive and are not used to expand conclusions.',
            'No feature was re-extracted and no image was generated or downloaded.',
            'The eigh FID bootstrap backend was accepted only because it reproduced the frozen '
            f'scipy sqrtm FID within {FID_RELATIVE_TOLERANCE:g} relative on all three 1000-row '
            'subsets; exact floating-point differences across hardware remain possible.',
        ],
    }
    json.dumps(report, allow_nan=False)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))
    return output_path, report


def load_seed_inputs_from_specs(specs, stats_path):
    """Load frozen bundles given explicit (seed, run_dir) pairs."""
    seeds = []
    for seed, run_dir in specs:
        run_dir = Path(run_dir)
        loaded = bootstrap.load_frozen_inputs(run_dir, stats_path)
        manifest = json.loads(_manifest_path(run_dir).read_text())
        quality = loaded['quality']

        for name, key in (('reference_features', 'feature_sha256'),
                          ('reference_labels', 'labels_sha256')):
            manifest_hash = manifest['arrays'][name]['array_sha256']
            if manifest_hash != quality['reference'][key]:
                raise ValueError(f'seed {seed}: manifest {name} hash differs from e4_quality.json')

        labels = np.asarray(loaded['generated_labels'], dtype=np.int64)
        counts = np.bincount(labels, minlength=N_CLASSES)
        if not np.array_equal(counts, np.full(N_CLASSES, N_PER_CLASS)):
            raise ValueError(f'seed {seed}: generated_labels are not {N_PER_CLASS} per class: '
                             f'{counts.tolist()}')
        if not np.all(np.diff(labels) >= 0):
            raise ValueError(f'seed {seed}: generated_labels are not sorted by class')

        seeds.append({'seed': int(seed), 'run_id': run_dir.name,
                      'run_dir': str(run_dir.resolve()), 'loaded': loaded,
                      'manifest': manifest})

    reference = verify_reference_consistency([
        {'seed': item['seed'],
         'reference_features': item['loaded']['reference_features'],
         'reference_labels': item['loaded']['reference_labels'],
         'reference_feature_sha256': item['loaded']['quality']['reference']['feature_sha256'],
         'reference_labels_sha256': item['loaded']['quality']['reference']['labels_sha256']}
        for item in seeds])

    weights = {item['loaded']['quality']['inputs']['inception_weights']['sha256']
               for item in seeds}
    stats_hashes = {item['loaded']['quality']['inputs']['reference_stats']['sha256']
                    for item in seeds}
    if len(weights) != 1:
        raise ValueError(f'Inception weights sha256 differs across seeds: {sorted(weights)}')
    if len(stats_hashes) != 1:
        raise ValueError(f'reference statistics sha256 differs across seeds: '
                         f'{sorted(stats_hashes)}')
    stats_info = quality_e4.validate_reference_stats(stats_path)
    if stats_info['sha256'] not in stats_hashes:
        raise ValueError('on-disk reference statistics differ from the e4_quality.json hashes')

    label_hashes = {item['manifest']['arrays']['generated_labels']['array_sha256']
                    for item in seeds}
    if len(label_hashes) != 1:
        raise ValueError('generated_labels are not identical across the three seeds')

    return {'seeds': seeds, 'reference_features': reference['reference_features'],
            'reference_labels': reference['reference_labels'], 'reference': reference,
            'weights_sha256': weights.pop(), 'stats': stats_info,
            'label_hashes': label_hashes}


def main(argv=None):
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description='Merge three frozen E4 feature bundles into a 3000-sample report')
    parser.add_argument('--run-root', default=str(project_root / 'runs'))
    parser.add_argument('--stats',
                        default=str(project_root / 'inputs' / 'quality_cache'
                                    / quality_e4.CIFAR10_STATS_FILENAME))
    parser.add_argument('--output',
                        default=str(project_root / 'inputs' / 'quality_cache'
                                    / 'e4_quality_aggregate_3x1000.json'))
    parser.add_argument('--b', type=int, default=DEFAULT_B)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--alpha', type=float, default=ALPHA)
    parser.add_argument('--k', type=int, default=K)
    parser.add_argument('--device', default=None)
    parser.add_argument('--distance-chunk', type=int, default=4096)
    args = parser.parse_args(argv)
    path, report = build_report(
        args.run_root, args.stats, args.output, b=args.b, seed=args.seed,
        alpha=args.alpha, k=args.k, device=args.device,
        distance_chunk=args.distance_chunk)
    print(json.dumps({
        'output': str(path),
        'status': report['status'],
        'point_estimates': {name: {'fid': value['fid'],
                                   'recall_at_5': value['recall_at_5']}
                            for name, value in report['point_estimates'].items()},
        'primary': report['interpretation']['primary_comparison'],
        'primary_fid': report['interpretation']['primary_fid'],
        'primary_recall_at_5': report['interpretation']['primary_recall_at_5'],
        'unique_source_samples': report['bootstrap']['unique_source_samples_per_replicate'],
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
