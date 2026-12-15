from pathlib import Path

import pytest
import torch

from cdgauge_v5.external import kod_sampler
from cdgauge_v5.external.runner import load_config

REPO = (Path(__file__).resolve().parents[2]/'external/OrientationDiffusion')
CONFIG = (Path(__file__).resolve().parents[2]/'cdgauge_v5/configs/external_kod_sampler.yaml')

requires_repo = pytest.mark.skipif(not REPO.is_dir(), reason='KOD checkout is not available')


def test_config_keeps_the_released_configuration_in_the_sweep():
    cfg = load_config(CONFIG)
    assert cfg['model'] == 'kod_sampler'
    assert 1 in cfg['coarsen'], 'the released 99-step schedule must always be audited'


def test_config_rejects_a_sweep_without_the_released_configuration(tmp_path):
    text = CONFIG.read_text().replace('coarsen: [1, 10, 25]', 'coarsen: [10, 25]')
    path = tmp_path / 'bad.yaml'
    path.write_text(text)
    with pytest.raises(ValueError, match='coarsen must include 1'):
        load_config(path)


def test_config_rejects_an_unknown_key(tmp_path):
    text = CONFIG.read_text() + 'unexpected: 1\n'
    path = tmp_path / 'bad.yaml'
    path.write_text(text)
    with pytest.raises(ValueError, match='kod_sampler config must contain exactly'):
        load_config(path)


@requires_repo
def test_forward_override_is_bit_identical_in_the_released_float32_path():
    modules, _ = kod_sampler.import_upstream(kod_sampler.DEFAULT_REPO, kod_sampler.DEFAULT_SHIM)
    model = modules.UNet(img_size=32, device='cpu').eval()
    state = torch.get_rng_state()
    x = torch.randn(2, 3, 32, 32)
    t = torch.tensor([7, 7])
    with torch.no_grad():
        released = model(x, t)
        model.forward = kod_sampler.dtype_faithful_forward.__get__(model, type(model))
        overridden = model(x, t)
    torch.set_rng_state(state)
    assert torch.equal(released, overridden)


@requires_repo
def test_step_is_periodic_and_noise_enters_additively():
    """The two facts the identity-lift argument rests on, checked numerically."""
    modules, training = kod_sampler.import_upstream(kod_sampler.DEFAULT_REPO, kod_sampler.DEFAULT_SHIM)
    model = modules.UNet(img_size=32, device='cpu').eval().requires_grad_(False)
    model.forward = kod_sampler.dtype_faithful_forward.__get__(model, type(model))
    model = model.double()
    sampler = kod_sampler.FrozenSampler(model, training.OrientationDiffusion(img_size=32, device='cpu'),
                                        training.angle_space, 'cpu', torch.float64)
    torch.manual_seed(0)
    x = torch.randn(1, 3, 32, 32, dtype=torch.float64)
    noise_a = torch.randn(1, 3, 32, 32, dtype=torch.float64)
    noise_b = torch.randn(1, 3, 32, 32, dtype=torch.float64)
    with torch.no_grad():
        base = sampler.step(x, 99, noise_a)
        shifted = sampler.step(x + 2 * torch.pi, 99, noise_a)
        other = sampler.step(x, 99, noise_b)
    periodicity = (shifted - base - 2 * torch.pi).abs().max()
    assert periodicity < 1e-9, 'displacement must be 2*pi-periodic for the lift to be an identity lift'
    additive = (other - base - sampler.noise[99] * (noise_b - noise_a)).abs().max()
    assert additive < 1e-9, 'frozen noise must enter additively, so it cannot change any derivative'
