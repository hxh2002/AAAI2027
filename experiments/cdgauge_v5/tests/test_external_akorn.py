import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cdgauge_v5.external import akorn
from cdgauge_v5.external.runner import load_config, summarise

AKORN_ROOT = (Path(__file__).resolve().parents[2]/'external/akorn')
CONFIG = (Path(__file__).resolve().parents[2]/'cdgauge_v5/configs/external_akorn.yaml')
PREP = (Path(__file__).resolve().parents[2]/'cdgauge_v5/scripts/akorn_tetrominoes.py')

requires_akorn = pytest.mark.skipif(not AKORN_ROOT.is_dir(), reason='AKOrN checkout is not available')


def varint(value):
    out = b''
    while True:
        chunk = value & 0x7F
        value >>= 7
        out += bytes([chunk | (0x80 if value else 0x00)])
        if not value:
            return out


def length_field(number, payload):
    return varint((number << 3) | 2) + varint(len(payload)) + payload


def bytes_feature(chunks):
    body = b''.join(length_field(1, chunk) for chunk in chunks)
    return length_field(1, body)


def example(features):
    entries = b''.join(length_field(1, length_field(1, key.encode()) + length_field(2, feature))
                       for key, feature in features.items())
    return length_field(1, entries)


def load_prep():
    spec = importlib.util.spec_from_file_location('akorn_tetrominoes', PREP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_declares_the_self_trained_checkpoint_and_full_arch():
    cfg = load_config(CONFIG)
    assert cfg['model'] == 'akorn'
    assert set(cfg['arch']) == set(akorn.ARCH_KEYS)
    assert cfg['checkpoint'].endswith('ema_49.pth')
    assert cfg['arch']['J'] == 'attn' and cfg['arch']['L'] == 1 and cfg['arch']['ch'] == 128


def test_config_rejects_an_arch_that_does_not_match_the_official_constructor(tmp_path):
    text = CONFIG.read_text().replace('  gta: true', '  gta: true\n  unexpected: 1')
    path = tmp_path / 'bad.yaml'
    path.write_text(text)
    with pytest.raises(ValueError, match='akorn arch must contain exactly'):
        load_config(path)


def test_tfrecord_parser_joins_bytes_split_into_single_byte_values():
    module = load_prep()
    image = np.arange(35 * 35 * 3, dtype=np.uint8).reshape(35, 35, 3)
    mask = np.zeros((4, 35, 35), dtype=np.uint8)
    mask[1, 5, 6] = 255
    mask[2, 7, 8] = 255
    payload = example({
        'image': bytes_feature([bytes([value]) for value in image.reshape(-1)]),
        'mask': bytes_feature([bytes([value]) for value in mask.reshape(-1)]),
    })
    decoded_image, decoded_label = module.decode(payload)
    assert decoded_image.shape == (3, 32, 32)
    np.testing.assert_allclose(decoded_image, image[1:33, 1:33].transpose(2, 0, 1) / 255.0)
    assert decoded_label.shape == (32, 32)
    assert decoded_label[4, 5] == 1 and decoded_label[6, 7] == 2
    assert decoded_label[0, 0] == 0


@requires_akorn
def test_checkpoint_is_a_self_trained_reproduction_not_an_author_release():
    config = load_config(CONFIG)
    checkpoint = Path(config['checkpoint'])
    if not checkpoint.is_file():
        pytest.skip('self-trained checkpoint has not been produced yet')
    net, metadata = akorn.load_model(checkpoint, config['akorn_root'], config['arch'], device='cpu')
    assert metadata['checkpoint_epoch'] == 49
    assert metadata['parameters'] == sum(p.numel() for p in net.parameters())
    assert metadata['source']['weight_search_scope'].startswith('GitHub releases')


telemetry = {
    'provenance': 'self_trained_reproduction_not_official_release',
    'audited_object': 'conditional map',
    'deterministic_given_x0_and_c': True,
    'identity_lift_applicable': False,
    'sphere_invariant': {'holding': True, 'max_deviation': 0.0},
    'radial_null_direction': {'max_response': 0.0, 'scope': 'radial'},
    'tangent_gain': {'median_of_medians': 0.5, 'min': 0.4, 'max': 0.6},
    'rows': [{'collapse': {'ratio': 0.25}}],
    'checkpoint': {'checkpoint_sha256': 'abc'},
    'evidence_level': 'descriptive float arithmetic on a self-trained checkpoint',
    'claim_boundary': 'local observation, not a certificate',
}


def test_summary_reports_akorn_provenance_and_evidence_level():
    summary = summarise({'model': 'akorn'}, [{'result': telemetry}])
    assert summary['status'] == 'completed'
    assert summary['provenance'] == 'self_trained_reproduction_not_official_release'
    assert summary['collapse_min_ratio'] == 0.25
    assert summary['identity_lift_applicable'] is False
