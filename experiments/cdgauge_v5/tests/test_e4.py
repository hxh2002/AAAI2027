import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from cdgauge_v5.core import Field
from cdgauge_v5.e4 import run_e4

CHECKPOINT = Path(str(Path(__file__).resolve().parents[2]/'cdgauge_v6/weights/cifar10_n1024.pt'))
OFFICIAL_BUNDLE = Path(__file__).resolve().parents[1] / 'inputs' / 'e4_official_1000'


class TinyDynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('K_drive', torch.zeros((1, 1, 1), dtype=torch.float32))

    def forward(self, x, t, drive):
        return torch.cat([torch.ones_like(x[:, :1]), torch.zeros_like(x[:, 1:])], dim=1)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.dynamics = TinyDynamics()
        self.dynamics.n = 1
        self.dynamics.state_dim = 2
        self.solver, self.num_steps, self.integration_time = 'euler', 10, 1.0
        self.eval()

    def _time_grid(self, device, dtype):
        return torch.linspace(0, 1, 11, device=device, dtype=dtype)

    def _class_drive(self, class_id):
        return self.dynamics.K_drive[class_id]


def tiny_field():
    return Field(np.ones(1), np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)),
                 np.zeros((1, 1, 1)), 'standard', 1, 1, 1)


class RecordingSampler(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.dynamics = SimpleNamespace(state_dim=1032, n=1024, num_classes=10)
        self.calls = []

    def _sample_initial_state(self, count, device=None, dtype=None, generator=None):
        self.calls.append({'count': count, 'device': str(device), 'dtype': str(dtype),
                           'generator_seed': None if generator is None else generator.initial_seed()})
        return torch.zeros((count, 1032), dtype=dtype, device=device)


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason='local official checkpoint unavailable; no download')
def test_parameters_explicit_seed_changes_only_seed_and_generator_hash():
    from cdgauge_v5.official_states import parameters
    default = parameters(CHECKPOINT)
    assert default == parameters(CHECKPOINT, seed=20261025)
    other = parameters(CHECKPOINT, seed=20261026)
    assert other['seed'] == 20261026
    changed = {key for key in default if default[key] != other[key]}
    assert changed == {'seed', 'code_sha256'}
    changed_code = {key for key in default['code_sha256']
                    if default['code_sha256'][key] != other['code_sha256'][key]}
    assert changed_code == {'generator'}
    for key in set(default) - changed:
        assert other[key] == default[key]


@pytest.mark.skipif(not CHECKPOINT.is_file(),reason='local official checkpoint unavailable')
def test_existing_official_bundle_validates_and_wrong_seed_is_rejected(tmp_path):
    from cdgauge_v5.official_states import validate_bundle,generate
    # The historical bundle records a different torch version. Validate a new manifest and
    # independently check equality of the actual sample bytes to the archived digest.
    OFFICIAL_BUNDLE=generate(CHECKPOINT,tmp_path/'bank',seed=20261025)
    import hashlib
    raw=np.concatenate([np.load(OFFICIAL_BUNDLE/f'states_class{i:02d}.npy') for i in range(10)])
    assert hashlib.sha256(f'{raw.dtype.str}:{raw.shape}:'.encode()+raw.tobytes()).hexdigest()=='80cd7c6181b74535aaf0b20bed4e7b17dfd0db6760b743e9809c6d2f1a6fe779'
    bank = validate_bundle(OFFICIAL_BUNDLE, CHECKPOINT, 1032, list(range(10)), 100, 20261025)
    assert list(bank) == list(range(10))
    assert all(states.shape == (100, 1032) for states in bank.values())
    with pytest.raises(ValueError):
        validate_bundle(OFFICIAL_BUNDLE, CHECKPOINT, 1032, list(range(10)), 100, 20261026)


def test_generate_threads_explicit_seed_to_sampler(tmp_path, monkeypatch):
    from cdgauge_v5 import official_states
    model = RecordingSampler()
    monkeypatch.setattr(official_states, 'load_official', lambda checkpoint: (model, {}, None))
    checkpoint = tmp_path / 'checkpoint.pt'
    checkpoint.write_bytes(b'fake checkpoint for seed plumbing test')
    output = official_states.generate(checkpoint, tmp_path / 'bundle', seed=20261026)
    assert model.calls == [{'count': 1000, 'device': 'cpu', 'dtype': 'torch.float32',
                            'generator_seed': 20261026}]
    assert json.loads((output / 'parameters.json').read_text())['seed'] == 20261026
    assert json.loads((output / 'manifest.json').read_text())['parameters']['seed'] == 20261026


def test_e4_paired_paths_and_serialized_terminal_artifact(tmp_path):
    result = run_e4(TinyModel(), tiny_field(), np.array([[0., 1.], [2., 3.]]),
                    [0, 0], tmp_path, rtol=1e-9, atol=1e-11,
                    strict_rtol=1e-11, strict_atol=1e-13)
    assert result['status'] == 'terminal_state_only'
    assert result['quality_metrics']['status'] == 'not_run'
    assert result['paired_results'][0]['factory_vs_fp64_euler10']['raw_rms'] == pytest.approx(0, abs=1e-5)
    arrays = np.load(tmp_path / 'e4_terminal_states.npz')
    np.testing.assert_allclose(arrays['factory_euler10'], [[1., 1.], [3., 3.]], atol=1e-5)
    np.testing.assert_allclose(arrays['field_fp64_dopri5'], [[1., 1.], [3., 3.]], atol=1e-8)
    json.loads((tmp_path / 'e4.json').read_text())


@pytest.fixture
def official_bundle(tmp_path, monkeypatch):
    from pathlib import Path
    from cdgauge_v5 import official_states
    checkpoint = Path(str(Path(__file__).resolve().parents[2]/'cdgauge_v6/weights/cifar10_n1024.pt'))
    if not checkpoint.is_file():
        pytest.skip('local official checkpoint unavailable; no download')
    monkeypatch.setenv('TORCH_COMPILE_DISABLE', '1')
    bundle = official_states.generate(checkpoint, tmp_path / 'bundle')
    return checkpoint, bundle


def test_official_bundle_layout_determinism(official_bundle, tmp_path):
    from cdgauge_v5.official_states import generate, validate_bundle
    checkpoint, bundle = official_bundle
    bank = validate_bundle(bundle, checkpoint, 1032, list(range(10)), 100, 20261025)
    second = generate(checkpoint, tmp_path / 'second')
    assert json.loads((bundle / 'manifest.json').read_text()) == json.loads((second / 'manifest.json').read_text())
    from cdgauge_v5.core import load_official
    model, _, _ = load_official(checkpoint)
    expected = model._sample_initial_state(1000, device=torch.device('cpu'), dtype=torch.float32,
                                           generator=torch.Generator(device='cpu').manual_seed(20261025)).numpy()
    for c in range(10):
        assert bank[c].shape == (100, 1032)
        np.testing.assert_array_equal(bank[c], expected[c * 100:(c + 1) * 100])
    with pytest.raises(ValueError, match='configuration mismatch'):
        validate_bundle(bundle, checkpoint, 1032, list(reversed(range(10))), 100, 20261025)


@pytest.mark.parametrize('change', ['file_hash', 'layout', 'unknown', 'checkpoint', 'seed', 'type', 'total_hash'])
def test_official_bundle_rejects_tampering(official_bundle, change):
    from cdgauge_v5.runner import load_states
    checkpoint, bundle = official_bundle
    file = bundle / 'manifest.json'
    manifest = json.loads(file.read_text())
    if change == 'file_hash':
        state_file = bundle / 'states_class00.npy'
        state = np.load(state_file)
        state[0, 0] += 1
        np.save(state_file, state)
    elif change == 'layout':
        manifest['parameters']['label_layout'][0]['stop'] = 99
    elif change == 'unknown':
        manifest['parameters']['unknown'] = True
    elif change == 'type':
        manifest['type'] = 'unknown'
    elif change == 'total_hash':
        manifest['array_sha256'] = '0' * 64
    else:
        manifest['parameters'][change if change == 'seed' else 'checkpoint_sha256'] = 'tampered'
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_states({'initial_state': str(bundle), 'checkpoint': str(checkpoint),
                     'samples': 100, 'seed': 20261025}, 1032, list(range(10)))


def test_e4_refuses_unpinned_quality_metrics(tmp_path):
    with pytest.raises(ValueError, match='quality metrics refused'):
        run_e4(TinyModel(), tiny_field(), np.zeros((1, 2)), [0], tmp_path,
               quality_features={'path': '/tmp/reference'})


def test_e4_consumes_frozen_feature_bundle(tmp_path):
    bundle = tmp_path / 'features.npz'
    generated = np.array([[0., 0.], [10., 0.], [0., 10.]])
    reference = np.array([[4., 0.], [4.1, .1], [100., 100.]])
    np.savez(bundle, generated=generated, reference=reference)
    import hashlib
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    result = run_e4(TinyModel(), tiny_field(), np.array([[0., 1.]]), [0], tmp_path / 'run',
                    quality_features={'path': str(bundle), 'sha256': digest}, quality_k=1)
    metrics = result['quality_metrics']
    assert metrics['status'] == 'computed_from_frozen_feature_bundle'
    assert metrics['bundle_sha256'] == digest
    assert np.isfinite(metrics['frechet_distance'])
    assert metrics['k'] == 1
    assert metrics['recall_at_k'] == pytest.approx(2 / 3)
