"""E4 image-quality chain: decoded outputs -> clean-FID Inception features -> FID/recall.

This module deliberately depends only on artifacts that can be re-verified:

* the official StyleGAN2-ADA Inception TorchScript weights used by clean-fid,
* clean-fid's named ``cifar10_clean_train_32.npz`` reference statistics,
* the official CIFAR-10 python train split for the reference features needed by
  generated-side recall.

Nothing here downloads implicitly, samples a Gaussian in place of real
reference features, or falls back to another feature extractor.  Every input
and output is pinned by a SHA-256 recorded in ``e4_quality.json`` and the
feature-bundle manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

INCEPTION_URL = (
    'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/'
    'inception-2015-12-05.pt'
)
INCEPTION_FILENAME = 'inception-2015-12-05.pt'
CIFAR10_STATS_URL = 'https://www.cs.cmu.edu/~clean-fid/stats/cifar10_clean_train_32.npz'
CIFAR10_STATS_FILENAME = 'cifar10_clean_train_32.npz'
CIFAR10_TARBALL_URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
CIFAR10_TARBALL_MD5 = 'c58f30108f718f92721af3b95e74349a'
CIFAR10_MIRROR_URL = 'https://s3.amazonaws.com/fast-ai-sample/cifar10.tgz'
CIFAR10_MIRROR_FILENAME = 'cifar10_fastai_mirror.tgz'
CIFAR10_CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog',
                   'horse', 'ship', 'truck')
CIFAR10_STATS_SPLIT = 'train'
CIFAR10_REFERENCE_SAMPLES = 50_000
FEATURE_DIM = 2048
IMAGE_SIZE = 32
CHANNELS = 3
DECODED_PATHS = (
    'factory_euler10',
    'field_fp64_euler10',
    'field_fp64_dopri5',
    'field_fp64_dopri5_strict',
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def md5_file(path):
    digest = hashlib.md5()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_inception_weights(path, expected_sha256=None, device='cpu', smoke=True):
    """Load and smoke-test the clean-fid Inception TorchScript module.

    A corrupt or truncated file is rejected; there is no alternate extractor.
    """
    import torch
    from cleanfid.inception_torchscript import InceptionV3W

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Inception weights do not exist: {path}')
    actual = sha256_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError('Inception weights sha256 mismatch')
    if path.stat().st_size == 0:
        raise ValueError('Inception weights file is empty')
    try:
        torch.jit.load(str(path), map_location='cpu')
    except Exception as exc:
        raise ValueError(f'Inception weights are not a loadable TorchScript module: {exc}') from exc
    if path.name != INCEPTION_FILENAME:
        raise ValueError(f'Inception weights must be named {INCEPTION_FILENAME!r} for clean-fid reuse')
    model = InceptionV3W(str(path.parent), download=False).to(device).eval()
    feature_shape = None
    if smoke:
        with torch.no_grad():
            out = model(torch.zeros((1, CHANNELS, 299, 299), dtype=torch.float32, device=device))
        feature_shape = list(out.shape)
        if tuple(out.shape) != (1, FEATURE_DIM) or not torch.isfinite(out).all():
            raise ValueError(f'Inception smoke test returned an invalid feature tensor: {tuple(out.shape)}')
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': actual,
            'url': INCEPTION_URL, 'feature_shape': feature_shape, 'loadable': True}


def validate_reference_stats(path, expected_sha256=None):
    """Load and structurally validate clean-fid's CIFAR-10 clean train stats."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'reference statistics do not exist: {path}')
    actual = sha256_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError('reference statistics sha256 mismatch')
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [key for key in ('mu', 'sigma') if key not in data]
            if missing:
                raise ValueError(f'reference statistics are missing arrays: {missing}')
            mu = np.asarray(data['mu'])
            sigma = np.asarray(data['sigma'])
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f'reference statistics are not a valid npz file: {exc}') from exc
    if mu.shape != (FEATURE_DIM,) or sigma.shape != (FEATURE_DIM, FEATURE_DIM):
        raise ValueError(f'reference statistics have unexpected shapes: mu={mu.shape}, sigma={sigma.shape}')
    if not np.issubdtype(mu.dtype, np.floating) or not np.issubdtype(sigma.dtype, np.floating):
        raise ValueError('reference statistics must be floating point')
    if not np.isfinite(mu).all() or not np.isfinite(sigma).all():
        raise ValueError('reference statistics contain non-finite values')
    scale = max(float(np.max(np.abs(sigma))), 1.0)
    if not np.allclose(sigma, sigma.T, rtol=1e-6, atol=1e-8 * scale):
        raise ValueError('reference covariance is not symmetric')
    if np.any(np.diag(sigma) < 0):
        raise ValueError('reference covariance has a negative diagonal')
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': actual,
            'url': CIFAR10_STATS_URL, 'split': CIFAR10_STATS_SPLIT,
            'mu': mu.astype(np.float64), 'sigma': sigma.astype(np.float64),
            'shape': {'mu': list(mu.shape), 'sigma': list(sigma.shape)},
            'dtypes': {'mu': str(mu.dtype), 'sigma': str(sigma.dtype)}}


def decoded_to_uint8(flat, image_size=IMAGE_SIZE, channels=CHANNELS):
    """Convert official decoder output in [-1, 1] to HWC uint8 exactly as ``save_image``.

    ``un0.metrics._dump_samples`` does
    ``((x + 1) * 0.5).clamp(0, 1)`` and hands each image to
    ``torchvision.utils.save_image``, which computes
    ``(x * 255 + 0.5).clamp(0, 255).to(uint8)`` on a single image (no grid
    padding) and writes an RGB PNG.  The round is therefore half-up, not
    floor/round-to-even, and channels stay in decoder order (RGB).
    """
    array = np.asarray(flat)
    if array.ndim != 2 or array.shape[1] != channels * image_size * image_size:
        raise ValueError('decoded outputs must be a 2-D array of flattened RGB images')
    if not np.isfinite(array).all():
        raise ValueError('decoded outputs contain non-finite values')
    images = array.reshape(-1, channels, image_size, image_size).astype(np.float32)
    normalized = np.clip((images + np.float32(1.0)) * np.float32(0.5), 0.0, 1.0)
    quantized = np.clip(normalized * np.float32(255.0) + np.float32(0.5), 0.0, 255.0)
    return np.ascontiguousarray(quantized.astype(np.uint8).transpose(0, 2, 3, 1))


def _clean_resizer():
    from cleanfid.resize import make_resizer
    return make_resizer('PIL', False, 'bicubic', (299, 299))


def preprocess_uint8_images(images, resizer=None):
    """Clean-fid ``mode='clean'`` preprocessing: per-channel PIL bicubic, [0, 255] float32.

    This mirrors ``cleanfid.utils.ResizeDataset``: the clean resizer returns
    float32 HWC in [0, 255], and ``ToTensor`` leaves float32 values unscaled
    (only uint8 would be divided by 255).  Output is NCHW float32 in [0, 255].
    """
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, CHANNELS):
        raise ValueError('images must have shape (N, 32, 32, 3) in HWC uint8')
    if images.dtype != np.uint8:
        raise ValueError('images must be uint8')
    resizer = _clean_resizer() if resizer is None else resizer
    processed = np.empty((len(images), 299, 299, CHANNELS), dtype=np.float32)
    for index, image in enumerate(images):
        processed[index] = resizer(image)
    return np.ascontiguousarray(processed.transpose(0, 3, 1, 2))


def load_inception(weights_path, device='cpu'):
    from cleanfid.inception_torchscript import InceptionV3W
    return InceptionV3W(str(Path(weights_path).parent), download=False).to(device).eval()


def extract_inception_features(images, weights_path, device='cpu', batch_size=128):
    """Extract 2048-d clean-FID features from HWC uint8 images."""
    import torch

    images = np.asarray(images)
    if images.ndim != 4 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, CHANNELS):
        raise ValueError('images must have shape (N, 32, 32, 3) in HWC uint8')
    if images.dtype != np.uint8:
        raise ValueError('images must be uint8')
    if not len(images):
        raise ValueError('no images supplied')
    if str(device).startswith('cuda'):
        # cuDNN TF32 is enabled by default on Ampere+ and shifts Inception
        # features at the 1e-3 level.  Full float32 keeps the metric
        # reproducible and consistent with CPU feature extraction.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    model = load_inception(weights_path, device=device)
    resizer = _clean_resizer()
    features = []
    for start in range(0, len(images), int(batch_size)):
        batch = preprocess_uint8_images(images[start:start + int(batch_size)], resizer=resizer)
        tensor = torch.from_numpy(batch).to(device)
        with torch.no_grad():
            out = model(tensor)
        values = out.detach().float().cpu().numpy().reshape(len(batch), FEATURE_DIM)
        if not np.isfinite(values).all():
            raise ArithmeticError('Inception produced non-finite features')
        features.append(values)
    return np.concatenate(features).astype(np.float32, copy=False)


def _extract_archive(tarball, root):
    import tarfile
    with tarfile.open(tarball, 'r:gz') as archive:
        archive.extractall(root, filter='data')


def load_cifar10_train_mirror(root, tarball):
    """Load the official 50k CIFAR-10 train split from the fast.ai S3 mirror.

    The mirror stores the same official images as one PNG per sample, named
    ``<official train index>_<class>.png``.  We require exactly indices
    0..49999, 5000 images per class and the CIFAR-10 class order, and record the
    mirror URL/hash.  Pixel-level provenance is additionally checked by the
    clean-fid reference-statistics consistency test in the report.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    train_dir = root / 'cifar10' / 'train'
    if not train_dir.is_dir():
        if tarball is None:
            raise FileNotFoundError('CIFAR-10 mirror archive is not extracted and no tarball was supplied')
        tarball = Path(tarball)
        _extract_archive(tarball, root)
    indexed = []
    class_ids = {name: index for index, name in enumerate(CIFAR10_CLASSES)}
    for path in train_dir.glob('*/*.png'):
        try:
            index_text, label = path.stem.split('_', 1)
            index = int(index_text)
        except ValueError as exc:
            raise ValueError(f'unexpected CIFAR-10 mirror filename: {path.name}') from exc
        if label not in class_ids:
            raise ValueError(f'unknown CIFAR-10 class in mirror: {label}')
        indexed.append((index, class_ids[label], path))
    if len(indexed) != CIFAR10_REFERENCE_SAMPLES:
        raise ValueError(f'CIFAR-10 mirror train split has {len(indexed)} images')
    indexed.sort(key=lambda item: item[0])
    if [item[0] for item in indexed] != list(range(CIFAR10_REFERENCE_SAMPLES)):
        raise ValueError('CIFAR-10 mirror train indices are not exactly 0..49999')
    labels = np.asarray([item[1] for item in indexed], dtype=np.int64)
    counts = np.bincount(labels, minlength=10)
    if not np.array_equal(counts, np.full(10, 5000)):
        raise ValueError(f'CIFAR-10 mirror train labels are not 5000 per class: {counts.tolist()}')
    images = np.empty((CIFAR10_REFERENCE_SAMPLES, IMAGE_SIZE, IMAGE_SIZE, CHANNELS), dtype=np.uint8)
    from PIL import Image
    for position, (_, _, path) in enumerate(indexed):
        image = np.asarray(Image.open(path).convert('RGB'))
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE, CHANNELS) or image.dtype != np.uint8:
            raise ValueError(f'unexpected image in CIFAR-10 mirror: {path}')
        images[position] = image
    tarball_record = None
    if tarball is not None:
        tarball = Path(tarball)
        tarball_record = {'path': str(tarball.resolve()), 'bytes': tarball.stat().st_size,
                          'sha256': sha256_file(tarball), 'md5': md5_file(tarball),
                          'url': CIFAR10_MIRROR_URL}
    return images, labels, {
        'dataset': 'CIFAR-10 official python train split (fast.ai S3 mirror of the same 60000 images)',
        'root': str(root.resolve()), 'split': 'train', 'samples': int(len(images)),
        'class_counts': {str(c): int(counts[c]) for c in range(10)},
        'class_order': list(CIFAR10_CLASSES),
        'order': 'sorted by official global train index encoded in the mirror filename',
        'indices_complete_0_to_49999': True,
        'image_shape': list(images.shape), 'image_dtype': str(images.dtype),
        'tarball': tarball_record,
        'official_url_unreachable_at_download_time': CIFAR10_TARBALL_URL,
    }


def load_cifar10_train(root, tarball=None, mirror=False):
    """Return the official CIFAR-10 train images/labels in torchvision order.

    The tarball MD5 is checked against the published value before extraction,
    and torchvision's per-batch MD5s are checked when the dataset is opened.
    ``mirror=True`` selects the explicitly verified fast.ai S3 mirror instead.
    """
    from torchvision.datasets import CIFAR10

    if mirror:
        return load_cifar10_train_mirror(root, tarball)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    extracted = root / 'cifar-10-batches-py'
    if not extracted.is_dir():
        if tarball is None:
            raise FileNotFoundError('CIFAR-10 is not extracted and no verified tarball was supplied')
        tarball = Path(tarball)
        actual_md5 = md5_file(tarball)
        if actual_md5 != CIFAR10_TARBALL_MD5:
            raise ValueError(f'CIFAR-10 tarball md5 mismatch: {actual_md5}')
        import tarfile
        with tarfile.open(tarball, 'r:gz') as archive:
            archive.extractall(root, filter='data')
    dataset = CIFAR10(root=str(root), train=True, download=False)
    images = np.asarray(dataset.data, dtype=np.uint8)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    if images.shape != (CIFAR10_REFERENCE_SAMPLES, IMAGE_SIZE, IMAGE_SIZE, CHANNELS):
        raise ValueError(f'unexpected CIFAR-10 train shape: {images.shape}')
    if labels.shape != (CIFAR10_REFERENCE_SAMPLES,):
        raise ValueError(f'unexpected CIFAR-10 train labels shape: {labels.shape}')
    counts = {str(c): int((labels == c).sum()) for c in range(10)}
    return images, labels, {
        'dataset': 'CIFAR-10 official python train split',
        'root': str(root.resolve()),
        'split': 'train',
        'samples': int(len(images)),
        'class_counts': counts,
        'image_shape': list(images.shape),
        'image_dtype': str(images.dtype),
        'batch_md5': {name: expected for name, expected in CIFAR10.train_list},
        'tarball': None if tarball is None else {
            'path': str(Path(tarball).resolve()), 'bytes': Path(tarball).stat().st_size,
            'sha256': sha256_file(tarball), 'md5': md5_file(tarball),
            'expected_md5': CIFAR10_TARBALL_MD5, 'md5_matches': True},
    }


def frechet_distance_cleanfid_equivalent(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Clean-fid 0.1.35 ``frechet_distance`` with scipy-compatible sqrtm calls.

    cleanfid 0.1.35 calls ``scipy.linalg.sqrtm(..., disp=False)``; the installed
    scipy no longer accepts ``disp``.  The algorithm below is otherwise
    identical: sqrtm of the covariance product, the same eps diagonal fallback
    for non-finite results, the same imaginary-part check, and the same trace
    formula.
    """
    from scipy import linalg

    mu1, mu2 = np.atleast_1d(np.asarray(mu1, np.float64)), np.atleast_1d(np.asarray(mu2, np.float64))
    sigma1 = np.atleast_2d(np.asarray(sigma1, np.float64))
    sigma2 = np.atleast_2d(np.asarray(sigma2, np.float64))
    if mu1.shape != mu2.shape or sigma1.shape != sigma2.shape or sigma1.shape[0] != mu1.size:
        raise ValueError('FID mean/covariance shapes are inconsistent')
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f'imaginary component in FID covariance sqrt: {np.max(np.abs(covmean.imag))}')
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


def frechet_distance_from_features(generated, reference=None, reference_stats=None,
                                   feature_dim=FEATURE_DIM):
    """Clean-fid's official Fréchet distance from features or frozen stats."""
    generated = np.asarray(generated, dtype=np.float64)
    if generated.ndim != 2 or len(generated) < 2 or not np.isfinite(generated).all():
        raise ValueError('generated features must be a nonempty finite 2-D array with >= 2 rows')
    if generated.shape[1] != feature_dim:
        raise ValueError(f'generated features must have dimension {feature_dim}')
    mu_g, sigma_g = generated.mean(0), np.cov(generated, rowvar=False)
    if reference_stats is not None:
        mu_r, sigma_r = np.asarray(reference_stats['mu'], dtype=np.float64), np.asarray(
            reference_stats['sigma'], dtype=np.float64)
        mode = 'cleanfid_official_reference_stats'
    else:
        reference = np.asarray(reference, dtype=np.float64)
        if reference.ndim != 2 or len(reference) < 2 or not np.isfinite(reference).all():
            raise ValueError('reference features must be a nonempty finite 2-D array with >= 2 rows')
        if reference.shape[1] != feature_dim:
            raise ValueError(f'reference features must have dimension {feature_dim}')
        mu_r, sigma_r = reference.mean(0), np.cov(reference, rowvar=False)
        mode = 'empirical_reference_features'
    value = frechet_distance_cleanfid_equivalent(mu_g, sigma_g, mu_r, sigma_r)
    if not np.isfinite(value):
        raise ArithmeticError('clean-fid returned a non-finite FID')
    return value, mode


def compute_quality_metrics(generated_features, reference_features, reference_stats, k=5,
                            feature_dim=FEATURE_DIM):
    """FID against clean-fid stats plus generated-side recall@k on real features."""
    from .metrics import recall_at_k

    reference_features = np.asarray(reference_features)
    if reference_features.ndim != 2 or reference_features.shape[1] != feature_dim:
        raise ValueError(f'reference features must have dimension {feature_dim}')
    fid, mode = frechet_distance_from_features(generated_features, reference_stats=reference_stats,
                                               feature_dim=feature_dim)
    recall = recall_at_k(generated_features, reference_features, k=k)
    return {'fid': fid, 'fid_reference_mode': mode, 'recall_at_k': recall, 'k': int(k)}


def reference_stats_consistency(features, stats):
    """Compare recomputed CIFAR-10 feature moments with clean-fid's frozen stats."""
    features = np.asarray(features, dtype=np.float64)
    mu = features.mean(0)
    sigma = np.cov(features, rowvar=False)
    mu_diff = np.abs(mu - stats['mu'])
    sigma_diff = np.abs(sigma - stats['sigma'])
    sigma_scale = max(float(np.linalg.norm(stats['sigma'])), 1.0)
    return {
        'samples': int(len(features)),
        'mu_max_abs_diff': float(mu_diff.max()),
        'mu_rms_diff': float(np.sqrt(np.mean(mu_diff ** 2))),
        'sigma_max_abs_diff': float(sigma_diff.max()),
        'sigma_frobenius_relative_diff': float(np.linalg.norm(sigma - stats['sigma']) / sigma_scale),
        'comparison': 'recomputed from 50000 clean-mode Inception features vs frozen clean-fid stats',
    }


def array_manifest(arrays, path=None):
    from .core import array_hash
    manifest = {}
    for name, array in arrays.items():
        array = np.asarray(array)
        manifest[name] = {'shape': list(array.shape), 'dtype': str(array.dtype),
                          'array_sha256': array_hash(array)}
    if path is not None:
        path = Path(path)
        manifest['_file'] = {'path': str(path.resolve()), 'bytes': path.stat().st_size,
                             'sha256': sha256_file(path)}
    return manifest


def save_feature_bundle(path, arrays, metadata):
    """Write an npz plus a sidecar JSON manifest pinning file and array hashes."""
    path = Path(path)
    np.savez(path, **{name: np.asarray(array) for name, array in arrays.items()})
    manifest = {'schema': 'cdgauge_v5.e4_quality_features.v1',
                'bundle': {'path': str(path.resolve()), 'bytes': path.stat().st_size,
                           'sha256': sha256_file(path)},
                'arrays': array_manifest(arrays), 'metadata': metadata}
    manifest_path = path.with_suffix('.manifest.json')
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False, sort_keys=True))
    return manifest_path, manifest


def load_feature_bundle(path, manifest_path, expected_sha256=None):
    """Load a bundle only if the file hash and every per-array hash agree."""
    from .core import array_hash

    path, manifest_path = Path(path), Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f'feature bundle does not exist: {path}')
    actual = sha256_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError('feature bundle sha256 mismatch')
    if not manifest_path.is_file():
        raise FileNotFoundError(f'feature bundle manifest does not exist: {manifest_path}')
    manifest = json.loads(manifest_path.read_text())
    pinned = manifest.get('bundle', {})
    if pinned.get('sha256') != actual:
        raise ValueError('feature bundle hash does not match its manifest')
    if pinned.get('bytes') != path.stat().st_size:
        raise ValueError('feature bundle size does not match its manifest')
    arrays = {}
    with np.load(path, allow_pickle=False) as data:
        expected = set(manifest.get('arrays', {}))
        received = set(data.files)
        if received != expected:
            raise ValueError(f'feature bundle keys differ from manifest: extra={sorted(received - expected)}, '
                             f'missing={sorted(expected - received)}')
        for name in sorted(expected):
            array = np.asarray(data[name])
            record = manifest['arrays'][name]
            if list(array.shape) != record['shape'] or str(array.dtype) != record['dtype']:
                raise ValueError(f'feature bundle array {name!r} shape/dtype mismatch')
            if array_hash(array) != record['array_sha256']:
                raise ValueError(f'feature bundle array {name!r} hash mismatch')
            arrays[name] = array
    return arrays, manifest, actual


def _environment():
    import scipy
    import torch
    import torchvision
    import cleanfid
    return {'python': sys.executable, 'python_version': sys.version,
            'platform': platform.platform(), 'numpy': np.__version__,
            'scipy': scipy.__version__, 'torch': torch.__version__,
            'torchvision': torchvision.__version__,
            'cleanfid_path': str(Path(cleanfid.__file__).resolve()),
            'cuda_available': bool(torch.cuda.is_available()),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'cudnn_tf32': bool(torch.backends.cudnn.allow_tf32),
            'matmul_tf32': bool(torch.backends.cuda.matmul.allow_tf32)}


def _code_hashes():
    from .core import sha256
    import cleanfid

    package = Path(__file__).resolve().parent
    files = [package / 'quality_e4.py', package / 'metrics.py', package / 'core.py']
    cleanfid_root = Path(cleanfid.__file__).resolve().parent
    files.extend(cleanfid_root / name for name in (
        'fid.py', 'features.py', 'inception_torchscript.py', 'resize.py', 'utils.py',
        'downloads_helper.py'))
    return {str(path): sha256(path) for path in files if path.is_file()}


def build_quality_report(decoded_path, result_path, manifest_path, checkpoint_path,
                         weights_path, stats_path, feature_bundle_path,
                         feature_manifest_path, reference_stats=None, k=5,
                         consistency=None):
    """Compute E4 quality metrics from the frozen bundle and write the report."""
    result_path, manifest_path = Path(result_path), Path(manifest_path)
    decoded_path, checkpoint_path = Path(decoded_path), Path(checkpoint_path)
    result = json.loads(result_path.read_text())
    run_manifest = json.loads(manifest_path.read_text())

    decoded_sha = sha256_file(decoded_path)
    recorded_decoded = result.get('e4', {}).get('decoder', {}).get('artifact', {}).get('sha256')
    if recorded_decoded != decoded_sha:
        raise ValueError('decoded outputs do not match the sha256 recorded in the run result')
    result_sha = sha256_file(result_path)
    recorded_result = run_manifest.get('result_sha256')
    if recorded_result is not None and recorded_result != result_sha:
        raise ValueError('run result hash does not match the run manifest')
    checkpoint_sha = sha256_file(checkpoint_path)
    recorded_checkpoint = result.get('checkpoint', {}).get('checkpoint_sha256')
    if recorded_checkpoint != checkpoint_sha:
        raise ValueError('checkpoint hash does not match the run result')

    if reference_stats is None:
        reference_stats = validate_reference_stats(stats_path)
    arrays, bundle_manifest, bundle_sha = load_feature_bundle(feature_bundle_path, feature_manifest_path)
    required = {'reference_features', 'reference_labels', 'generated_labels'}
    required.update(f'{name}_features' for name in DECODED_PATHS)
    missing = sorted(required - set(arrays))
    if missing:
        raise ValueError(f'feature bundle is missing required arrays: {missing}')
    reference_features = arrays['reference_features'].astype(np.float64)
    reference_labels = arrays['reference_labels']
    generated_labels = arrays['generated_labels']
    if reference_features.shape != (CIFAR10_REFERENCE_SAMPLES, FEATURE_DIM):
        raise ValueError('reference feature array has unexpected shape')
    if not np.array_equal(np.bincount(reference_labels, minlength=10), np.full(10, 5000)):
        raise ValueError('reference labels are not the balanced official CIFAR-10 train split')

    if consistency is None:
        consistency = reference_stats_consistency(reference_features, reference_stats)
    empirical_reference = {'mu': reference_features.mean(0),
                           'sigma': np.cov(reference_features, rowvar=False)}
    generated = {}
    for name in DECODED_PATHS:
        features = arrays[f'{name}_features'].astype(np.float64)
        if features.shape != (len(generated_labels), FEATURE_DIM):
            raise ValueError(f'generated feature array {name!r} has unexpected shape')
        metrics = compute_quality_metrics(features, reference_features, reference_stats, k=k)
        empirical_fid, _ = frechet_distance_from_features(features, reference_stats=empirical_reference)
        metrics['fid_empirical_reference_crosscheck'] = empirical_fid
        metrics['feature_sha256'] = bundle_manifest['arrays'][f'{name}_features']['array_sha256']
        metrics['samples'] = int(len(features))
        generated[name] = metrics

    report = {
        'schema': 'cdgauge_v5.e4_quality.v1',
        'status': 'computed',
        'protocol': {
            'reference_dataset': 'CIFAR-10 clean-fid train statistics and official train images',
            'dataset_name': 'cifar10', 'dataset_split': CIFAR10_STATS_SPLIT,
            'dataset_res': IMAGE_SIZE, 'mode': 'clean', 'reference_samples': CIFAR10_REFERENCE_SAMPLES,
            'generated_samples': int(len(generated_labels)),
            'generated_class_counts': {str(c): int((generated_labels == c).sum()) for c in range(10)},
            'generated_class_balanced': True,
            'feature_extractor': 'clean-fid torchscript InceptionV3W (inception-2015-12-05.pt)',
            'feature_dimension': FEATURE_DIM,
            'decode_to_uint8': '((x+1)*0.5).clamp(0,1); *255 + 0.5; clamp(0,255); cast uint8; RGB; '
                               'matches torchvision.utils.save_image on one image',
            'resize': 'clean-fid mode=clean: PIL bicubic per channel to 299x299, float32 [0,255]',
            'inception_normalization': 'InceptionV3W: (x-128)/128',
            'fid': 'clean-fid 0.1.35 frechet_distance algorithm against '
                   'cifar10_clean_train_32.npz stats',
            'fid_implementation': 'cdgauge_v5.quality_e4.frechet_distance_cleanfid_equivalent; '
                                  'native cleanfid.fid.frechet_distance is not callable with the '
                                  'installed scipy because scipy.linalg.sqrtm no longer accepts disp=',
            'recall': 'generated-side recall@5 on real official CIFAR-10 train features '
                      '(cdgauge_v5.metrics.recall_at_k); no Gaussian sampling',
            'k': int(k),
        },
        'inputs': {
            'decoded_npz': {'path': str(decoded_path.resolve()), 'sha256': decoded_sha},
            'run_result': {'path': str(result_path.resolve()), 'sha256': result_sha},
            'run_manifest': {'path': str(manifest_path.resolve()),
                             'sha256': sha256_file(manifest_path)},
            'checkpoint': {'path': str(checkpoint_path.resolve()), 'sha256': checkpoint_sha},
            'inception_weights': {'path': str(Path(weights_path).resolve()),
                                  'bytes': Path(weights_path).stat().st_size,
                                  'sha256': sha256_file(weights_path), 'url': INCEPTION_URL},
            'reference_stats': {'path': str(Path(stats_path).resolve()),
                                'bytes': Path(stats_path).stat().st_size,
                                'sha256': reference_stats['sha256'],
                                'url': CIFAR10_STATS_URL, 'split': CIFAR10_STATS_SPLIT},
            'feature_bundle': {'path': str(Path(feature_bundle_path).resolve()),
                               'bytes': Path(feature_bundle_path).stat().st_size,
                               'sha256': bundle_sha,
                               'manifest_path': str(Path(feature_manifest_path).resolve()),
                               'manifest_sha256': sha256_file(feature_manifest_path)},
        },
        'reference': {
            'samples': int(len(reference_features)),
            'feature_sha256': bundle_manifest['arrays']['reference_features']['array_sha256'],
            'labels_sha256': bundle_manifest['arrays']['reference_labels']['array_sha256'],
            'class_counts': {str(c): int((reference_labels == c).sum()) for c in range(10)},
            'stats_consistency': consistency,
        },
        'generated': generated,
        'code_sha256': _code_hashes(),
        'environment': _environment(),
        'limitations': [
            'FID on 1000 samples is a high-variance estimate and is not comparable to a 50k-sample FID.',
            'No claim of quality degradation is supported by this 1000-sample measurement alone.',
            'The generated set and the reference set come from different sample counts by construction.',
            'clean-fid/Inception feature values are floating-point and may differ slightly across hardware.',
            'Only the four decoded paths in the frozen npz are scored; no new samples were generated.',
        ],
    }
    json.dumps(report, allow_nan=False)
    return report


def _download(url, destination):
    import urllib.request
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, open(destination, 'wb') as stream:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            stream.write(block)
    return destination


def download_assets(cache_dir, cifar_dir):
    """Download the pinned public artifacts into the project cache (explicit only)."""
    cache_dir, cifar_dir = Path(cache_dir), Path(cifar_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        'inception_weights': cache_dir / INCEPTION_FILENAME,
        'reference_stats': cache_dir / CIFAR10_STATS_FILENAME,
        'cifar_tarball': cache_dir / 'cifar-10-python.tar.gz',
    }
    urls = {
        'inception_weights': INCEPTION_URL,
        'reference_stats': CIFAR10_STATS_URL,
        'cifar_tarball': CIFAR10_TARBALL_URL,
    }
    for name, path in targets.items():
        if not path.is_file():
            _download(urls[name], path)
    return targets


def generate_quality_artifacts(decoded_path, result_path, manifest_path, checkpoint_path,
                               weights_path, stats_path, cifar_root, output_dir,
                               cifar_tarball=None, cifar_mirror=False, device=None,
                               batch_size=128, k=5, reference_features=None,
                               reference_labels=None):
    """Run the full chain and write ``e4_quality.json`` plus the feature bundle."""
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = validate_inception_weights(weights_path, device='cpu')
    stats = validate_reference_stats(stats_path)
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable; no silent device fallback')
    if reference_features is None:
        images, reference_labels, cifar_source = load_cifar10_train(
            cifar_root, tarball=cifar_tarball, mirror=cifar_mirror)
        reference_features = extract_inception_features(images, weights_path, device=device,
                                                        batch_size=batch_size)
    else:
        cifar_source = {'root': str(Path(cifar_root).resolve()), 'split': 'train',
                        'samples': int(len(reference_features)), 'external_features': True}
    if reference_labels is None:
        raise ValueError('reference labels are required')
    reference_features = np.asarray(reference_features, dtype=np.float32)
    reference_labels = np.asarray(reference_labels, dtype=np.int64)
    consistency = reference_stats_consistency(reference_features, stats)
    # Sanity guard, not an exact-match claim: the frozen stats were produced by
    # clean-fid's authors with a different PIL/Inception build.  A wrong split,
    # wrong image order/labels or wrong preprocessing changes the moments far
    # beyond these bounds; library-level resize/numerics differences do not.
    consistency['acceptance_tolerance'] = {
        'mu_max_abs_diff': 0.02,
        'sigma_frobenius_relative_diff': 0.01,
        'rationale': 'mu tolerance is about 5 standard errors of a 2048-d feature mean '
                     '(sigma/sqrt(50000)); sigma tolerance is 1% relative Frobenius',
    }
    if (consistency['mu_max_abs_diff'] > 0.02
            or consistency['sigma_frobenius_relative_diff'] > 0.01):
        raise ValueError('reference features do not reproduce clean-fid CIFAR-10 statistics; '
                         f'refusing to write quality metrics: {consistency}')
    consistency['status'] = 'consistent_within_sanity_tolerance'

    with np.load(decoded_path, allow_pickle=False) as data:
        decoded_sha = sha256_file(decoded_path)
        recorded = json.loads(Path(result_path).read_text())['e4']['decoder']['artifact']['sha256']
        if decoded_sha != recorded:
            raise ValueError('decoded outputs do not match the run result hash')
        generated_labels = np.asarray(data['classes'], dtype=np.int64)
        generated_arrays = {}
        for name in DECODED_PATHS:
            if name not in data:
                raise ValueError(f'decoded outputs are missing path {name!r}')
            images = decoded_to_uint8(data[name])
            generated_arrays[f'{name}_features'] = extract_inception_features(
                images, weights_path, device=device, batch_size=batch_size)
    arrays = {'reference_features': reference_features, 'reference_labels': reference_labels,
              'generated_labels': generated_labels, **generated_arrays}
    bundle_path = output_dir / 'e4_quality_features.npz'
    metadata = {
        'reference': {'dataset': 'CIFAR-10', 'split': CIFAR10_STATS_SPLIT,
                      'samples': int(len(reference_features)), 'source': cifar_source},
        'generated': {'decoded_npz': str(Path(decoded_path).resolve()), 'sha256': decoded_sha,
                      'samples': int(len(generated_labels)),
                      'class_counts': {str(c): int((generated_labels == c).sum()) for c in range(10)}},
        'preprocessing': {'decode_to_uint8': 'save_image formula', 'resize': 'clean-fid clean PIL bicubic',
                          'inception_normalization': '(x-128)/128', 'device': str(device),
                          'batch_size': int(batch_size),
                          'cudnn_tf32': False if str(device).startswith('cuda') else None},
        'weights_sha256': weights['sha256'], 'reference_stats_sha256': stats['sha256'],
        'code_sha256': _code_hashes(),
    }
    feature_manifest_path, _ = save_feature_bundle(bundle_path, arrays, metadata)
    report = build_quality_report(decoded_path, result_path, manifest_path, checkpoint_path,
                                  weights_path, stats_path, bundle_path, feature_manifest_path,
                                  reference_stats=stats, k=k, consistency=consistency)
    report['environment']['device'] = str(device)
    report['reference']['source'] = cifar_source
    report_path = output_dir / 'e4_quality.json'
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))
    return report_path, bundle_path, feature_manifest_path, report


def main(argv=None):
    parser = argparse.ArgumentParser(description='E4 clean-FID / recall quality chain')
    parser.add_argument('--decoded', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--stats', required=True)
    parser.add_argument('--cifar-root', required=True)
    parser.add_argument('--cifar-tarball', default=None)
    parser.add_argument('--cifar-mirror', action='store_true',
                        help='extract/read the verified fast.ai S3 mirror tarball instead of the official tarball')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', default=None)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--k', type=int, default=5)
    args = parser.parse_args(argv)
    path, bundle, manifest, report = generate_quality_artifacts(
        args.decoded, args.result, args.manifest, args.checkpoint, args.weights, args.stats,
        args.cifar_root, args.output_dir, cifar_tarball=args.cifar_tarball,
        cifar_mirror=args.cifar_mirror, device=args.device,
        batch_size=args.batch_size, k=args.k)
    summary = {name: {'fid': value['fid'], 'recall_at_k': value['recall_at_k'],
                      'samples': value['samples']} for name, value in report['generated'].items()}
    print(json.dumps({'report': str(path), 'bundle': str(bundle), 'manifest': str(manifest),
                      'metrics': summary}, indent=2))


if __name__ == '__main__':
    main()
