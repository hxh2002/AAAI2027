import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cdgauge_v5 import quality_e4 as quality
from cdgauge_v5.metrics import frechet_distance as metrics_frechet_distance

CACHE = Path(__file__).resolve().parents[2] / 'cdgauge_v6/weights'
WEIGHTS = CACHE / quality.INCEPTION_FILENAME
STATS = CACHE / quality.CIFAR10_STATS_FILENAME


def _save_image_reference(flat, path):
    """Run the official un0.metrics._dump_samples image path for one sample."""
    from torchvision.utils import save_image

    image = torch.as_tensor(flat, dtype=torch.float32).reshape(1, 3, 32, 32)[0]
    normalized = ((image + 1.0) * 0.5).clamp(0.0, 1.0)
    save_image(normalized, path)
    return np.asarray(Image.open(path).convert('RGB'))


def test_decoded_to_uint8_matches_official_save_image(tmp_path):
    flat = np.stack([
        np.full(3 * 32 * 32, -1.0, dtype=np.float32),
        np.full(3 * 32 * 32, 1.0, dtype=np.float32),
        np.linspace(-2.0, 2.0, 3 * 32 * 32, dtype=np.float32),
    ])
    actual = quality.decoded_to_uint8(flat)
    assert actual.shape == (3, 32, 32, 3) and actual.dtype == np.uint8
    for index in range(len(flat)):
        expected = _save_image_reference(flat[index], tmp_path / f'ref{index}.png')
        np.testing.assert_array_equal(actual[index], expected)
    assert actual[0].max() == 0
    assert actual[1].min() == 255


def test_decoded_to_uint8_boundary_rounding_is_half_up():
    flat = np.zeros((3, 3 * 32 * 32), dtype=np.float32)
    # x=0 -> normalized 0.5 -> 127.5 + 0.5 -> 128 (half-up, not truncation to 127).
    flat[0] = 0.0
    # x just below the half boundary -> 127.
    flat[1] = np.float32(2.0 * (127.499 / 255.0) - 1.0)
    # Values outside [-1, 1] are clipped before rounding.
    flat[2] = 7.0
    actual = quality.decoded_to_uint8(flat)
    assert actual[0].min() == actual[0].max() == 128
    assert actual[1].min() == actual[1].max() == 127
    assert actual[2].min() == actual[2].max() == 255


def test_decoded_to_uint8_preserves_rgb_channel_order():
    flat = np.empty((1, 3 * 32 * 32), dtype=np.float32)
    channels = flat.reshape(1, 3, 32, 32)
    channels[0, 0] = 1.0
    channels[0, 1] = 0.0
    channels[0, 2] = -1.0
    actual = quality.decoded_to_uint8(flat)[0]
    assert actual[..., 0].min() == actual[..., 0].max() == 255
    assert actual[..., 1].min() == actual[..., 1].max() == 128
    assert actual[..., 2].min() == actual[..., 2].max() == 0


def test_decoded_to_uint8_rejects_bad_input():
    with pytest.raises(ValueError, match='flattened RGB'):
        quality.decoded_to_uint8(np.zeros((2, 10)))
    bad = np.zeros((1, 3 * 32 * 32), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match='non-finite'):
        quality.decoded_to_uint8(bad)


def test_clean_preprocessing_matches_cleanfid_resize_dataset(tmp_path):
    from cleanfid.utils import ResizeDataset

    rng = np.random.default_rng(7)
    images = rng.integers(0, 256, size=(3, 32, 32, 3), dtype=np.uint8)
    paths = []
    for index, image in enumerate(images):
        path = tmp_path / f'{index}.npy'
        np.save(path, image)
        paths.append(str(path))
    official = np.stack([ResizeDataset(paths, mode='clean')[i].numpy() for i in range(len(paths))])
    ours = quality.preprocess_uint8_images(images)
    np.testing.assert_array_equal(ours, official)
    assert ours.dtype == np.float32 and ours.min() >= 0.0 and ours.max() <= 255.0


def test_preprocess_rejects_non_uint8():
    with pytest.raises(ValueError, match='uint8'):
        quality.preprocess_uint8_images(np.zeros((1, 32, 32, 3), dtype=np.float32))


@pytest.mark.skipif(not WEIGHTS.is_file(), reason='pinned Inception weights not in project cache')
def test_inception_validation_and_smoke_forward():
    info = quality.validate_inception_weights(WEIGHTS, device='cpu')
    assert info['bytes'] == 95_607_719
    assert len(info['sha256']) == 64
    assert info['feature_shape'] == [1, quality.FEATURE_DIM]
    with pytest.raises(ValueError, match='sha256 mismatch'):
        quality.validate_inception_weights(WEIGHTS, expected_sha256='0' * 64)


def test_inception_validation_rejects_non_torchscript(tmp_path):
    bad = tmp_path / quality.INCEPTION_FILENAME
    bad.write_bytes(b'not a torchscript module')
    with pytest.raises(ValueError, match='TorchScript'):
        quality.validate_inception_weights(bad)


@pytest.mark.skipif(not STATS.is_file(), reason='clean-fid CIFAR-10 stats not in project cache')
def test_reference_stats_validation_accepts_pinned_file():
    info = quality.validate_reference_stats(STATS)
    assert info['shape'] == {'mu': [2048], 'sigma': [2048, 2048]}
    assert info['split'] == 'train'
    assert info['bytes'] == 32_147_086
    with pytest.raises(ValueError, match='sha256 mismatch'):
        quality.validate_reference_stats(STATS, expected_sha256='0' * 64)


def test_reference_stats_validation_rejects_corrupt_files(tmp_path):
    corrupt = tmp_path / 'corrupt.npz'
    corrupt.write_bytes(b'PK\x03\x04 truncated garbage')
    with pytest.raises(ValueError, match='valid npz'):
        quality.validate_reference_stats(corrupt)
    wrong = tmp_path / 'wrong.npz'
    np.savez(wrong, mu=np.zeros(3), sigma=np.eye(3))
    with pytest.raises(ValueError, match='unexpected shapes'):
        quality.validate_reference_stats(wrong)
    nonfinite = tmp_path / 'nonfinite.npz'
    sigma = np.eye(quality.FEATURE_DIM)
    sigma[0, 0] = np.nan
    np.savez(nonfinite, mu=np.zeros(quality.FEATURE_DIM), sigma=sigma)
    with pytest.raises(ValueError, match='non-finite'):
        quality.validate_reference_stats(nonfinite)


def test_feature_bundle_roundtrip_and_tamper_rejection(tmp_path):
    rng = np.random.default_rng(11)
    arrays = {'generated': rng.normal(size=(6, 4)).astype(np.float32),
              'reference': rng.normal(size=(8, 4)).astype(np.float32),
              'generated_labels': np.arange(6, dtype=np.int64)}
    path = tmp_path / 'bundle.npz'
    manifest_path, _ = quality.save_feature_bundle(path, arrays, {'test': True})
    loaded, loaded_manifest, digest = quality.load_feature_bundle(path, manifest_path)
    assert loaded_manifest['bundle']['sha256'] == digest
    np.testing.assert_array_equal(loaded['reference'], arrays['reference'])

    with pytest.raises(ValueError, match='sha256 mismatch'):
        quality.load_feature_bundle(path, manifest_path, expected_sha256='0' * 64)

    tampered = json.loads(manifest_path.read_text())
    tampered['arrays']['generated']['array_sha256'] = '0' * 64
    manifest_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match='hash mismatch'):
        quality.load_feature_bundle(path, manifest_path)

    tampered = json.loads(manifest_path.read_text())
    tampered['bundle']['sha256'] = '0' * 64
    manifest_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match='does not match its manifest'):
        quality.load_feature_bundle(path, manifest_path)

    np.savez(path, **{**arrays, 'generated': arrays['generated'] + 1.0})
    with pytest.raises(ValueError, match='does not match its manifest'):
        quality.load_feature_bundle(path, manifest_path)


def test_fid_matches_cleanfid_reference_implementation_on_small_arrays(monkeypatch):
    import cleanfid.fid as cleanfid_fid
    from scipy import linalg

    rng = np.random.default_rng(13)
    generated = rng.normal(size=(40, 5))
    reference = rng.normal(size=(60, 5)) + 0.5
    mu_g, sigma_g = generated.mean(0), np.cov(generated, rowvar=False)
    mu_r, sigma_r = reference.mean(0), np.cov(reference, rowvar=False)

    actual, mode = quality.frechet_distance_from_features(generated, reference=reference, feature_dim=5)
    assert mode == 'empirical_reference_features'

    # cleanfid 0.1.35 still passes disp= to scipy.linalg.sqrtm; adapt only the
    # removed keyword so its reference implementation can run under this scipy.
    original_sqrtm = linalg.sqrtm

    def compat_sqrtm(matrix, disp=None, **kwargs):
        result = original_sqrtm(matrix, **kwargs)
        # scipy >=1.16 returns only the matrix; cleanfid's primary call unpacks
        # (matrix, error_estimate).  Its eps fallback calls without disp.
        return (result, 0.0) if disp is not None else result

    monkeypatch.setattr(cleanfid_fid.linalg, 'sqrtm', compat_sqrtm)
    expected = float(cleanfid_fid.frechet_distance(mu_g, sigma_g, mu_r, sigma_r))
    monkeypatch.undo()

    assert actual == pytest.approx(expected, abs=1e-8)
    assert actual == pytest.approx(metrics_frechet_distance(generated, reference), abs=1e-8)


def test_compute_quality_metrics_uses_real_reference_rows_for_recall():
    rng = np.random.default_rng(17)
    reference = rng.normal(size=(40, 4))
    generated = reference[:8] + 0.05
    stats = {'mu': reference.mean(0), 'sigma': np.cov(reference, rowvar=False)}
    result = quality.compute_quality_metrics(generated, reference, stats, k=3, feature_dim=4)
    distances = np.linalg.norm(generated[:, None, :] - generated[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    radii = np.sort(distances, axis=1)[:, 2]
    cross = np.linalg.norm(reference[:, None, :] - generated[None, :, :], axis=2)
    expected_recall = float(np.any(cross <= radii[None, :], axis=1).mean())
    assert result['recall_at_k'] == pytest.approx(expected_recall)
    assert result['k'] == 3
    assert np.isfinite(result['fid'])


@pytest.mark.skipif(not WEIGHTS.is_file(), reason='pinned Inception weights not in project cache')
def test_inception_feature_pipeline_matches_cleanfid_folder_route(tmp_path):
    from cleanfid.fid import get_files_features

    rng = np.random.default_rng(19)
    images = rng.integers(0, 256, size=(2, 32, 32, 3), dtype=np.uint8)
    files = []
    for index, image in enumerate(images):
        path = tmp_path / f'image{index}.png'
        Image.fromarray(image, mode='RGB').save(path)
        files.append(str(path))
    model = quality.load_inception(WEIGHTS, device='cpu')
    official = get_files_features(files, model=model, num_workers=0, batch_size=2,
                                  device=torch.device('cpu'), mode='clean', verbose=False)
    ours = quality.extract_inception_features(images, WEIGHTS, device='cpu', batch_size=2)
    np.testing.assert_allclose(ours, official, rtol=1e-5, atol=1e-5)
    assert ours.shape == (2, quality.FEATURE_DIM)
