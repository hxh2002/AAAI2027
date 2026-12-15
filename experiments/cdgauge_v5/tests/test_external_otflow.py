import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cdgauge_v5.external import kod, otflow
from cdgauge_v5.external.runner import completed_result, config_hash, load_config

OTFLOW_ROOT = (Path(__file__).resolve().parents[2]/'external/OT-Flow')
KOD_ROOT = (Path(__file__).resolve().parents[2]/'external/OrientationDiffusion')

requires_otflow = pytest.mark.skipif(not (OTFLOW_ROOT / otflow.CHECKPOINT_RELATIVE).is_file(),
                                     reason='OT-Flow checkpoint is not available')
requires_kod = pytest.mark.skipif(not (KOD_ROOT / 'train_orientation_diffusion.py').is_file(),
                                  reason='KOD source checkout is not available')


def tiny_potential(d=3, m=4, seed=7):
    import sys

    if str(OTFLOW_ROOT) not in sys.path:
        sys.path.insert(0, str(OTFLOW_ROOT))
    from src.Phi import Phi

    torch.manual_seed(seed)
    net = Phi(nTh=2, m=m, d=d, alph=[1.0, 1.0, 1.0]).double()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    net.eval()
    return net


@requires_otflow
def test_released_map_matches_official_integrator():
    net, metadata = otflow.load_checkpoint(device='cpu')
    net = net.double()
    reference, _ = otflow.load_reference_states(device='cpu', dtype='float64')
    states = reference[:3]
    ours = otflow.xmap(net, states, [0.0, 1.0], 18, metadata['alpha'], 'rk4')
    official = otflow.official_xmap(net, states, [0.0, 1.0], 18, metadata['alpha'], 'rk4',
                                    root=OTFLOW_ROOT)
    assert torch.allclose(ours, official[:, :states.shape[1]], atol=1e-10, rtol=1e-10)


@requires_otflow
def test_single_step_jacobian_matches_finite_difference_on_released_weights():
    net, metadata = otflow.load_checkpoint(device='cpu')
    net = net.double()
    reference, _ = otflow.load_reference_states(device='cpu', dtype='float64')
    state = reference[0]
    exact = otflow.jacobian(net, state, [0.0, 1.0], 2, metadata['alpha'], 'rk4')
    approx = otflow.jacobian_finite_difference(net, state, [0.0, 1.0], 2, metadata['alpha'], 'rk4',
                                               step=1e-6)
    scale = max(1.0, exact.abs().max().item())
    assert (exact - approx).abs().max().item() <= 1e-7 * scale


def test_linear_part_of_released_rk4_is_the_fourth_order_polynomial():
    d = 3
    net = tiny_potential(d=d, m=4)
    with torch.no_grad():
        for layer in net.N.layers:
            layer.weight.zero_()
            layer.bias.zero_()
        net.w.weight.zero_()
        net.c.weight.zero_()
        net.c.bias.zero_()
        net.A.copy_(torch.tensor([[0.4, -0.2, 0.1, 0.0],
                                  [0.0, 0.5, 0.2, 0.0],
                                  [0.1, 0.0, -0.3, 0.0],
                                  [0.2, 0.1, 0.0, 0.0]], dtype=torch.float64))
    alpha = [1.0, 1.0, 1.0]
    h = 0.05
    q = net.A.t() @ net.A
    B = -q[:d, :d] / alpha[0]
    state = torch.tensor([[0.3, -0.4, 0.2]], dtype=torch.float64)
    mapped = otflow.xmap(net, state, [0.0, h], 1, alpha, 'rk4')
    z = h * B
    polynomial = torch.eye(d, dtype=torch.float64) + z + z @ z / 2 + z @ z @ z / 6 + z @ z @ z @ z / 24
    expected = state @ polynomial.t()
    assert torch.allclose(mapped, expected, atol=1e-12, rtol=1e-12)


@requires_otflow
def test_structure_audit_reports_singular_linear_term_but_positive_step_polynomial():
    net, metadata = otflow.load_checkpoint(device='cpu')
    audit = otflow.structure_audit(net, metadata)
    assert audit['B_rank'] < audit['state_dimension']
    assert audit['B_invertible'] is False
    assert audit['P4_positive_on_spectrum'] is True
    assert audit['linear_part_invertible_each_step'] is True
    assert audit['degree_of_released_map'] == 1
    assert audit['bounded_displacement_float64_upper_bound'] > 0


@requires_otflow
def test_checkpoint_identity_is_pinned_and_reproducible():
    net_one, first = otflow.load_checkpoint(device='cpu')
    net_two, second = otflow.load_checkpoint(device='cpu')
    assert first['checkpoint_sha256'] == second['checkpoint_sha256']
    assert first['data_dimension'] == 43
    for left, right in zip(net_one.parameters(), net_two.parameters()):
        assert torch.equal(left, right)


@requires_kod
def test_kod_source_audit_marks_identity_lift_not_applicable():
    root = kod.resolve_root(KOD_ROOT)
    audit = kod.structure_audit(root)
    assert audit['released_sampler_stochastic'] is True
    assert audit['periodic_identity_lift_applicable'] is False
    assert audit['post_update_wrap_in_sample'] is True
    assert audit['post_update_wrap_in_sample_noise'] is False
    assert audit['sampler_variants_differ'] is True
    assert audit['markers']['wrap_function'] is not None
    assert audit['un0_shared_factor_applicable'] is False


@requires_kod
def test_kod_source_configuration_defaults_and_schedule():
    config = kod.source_configuration(KOD_ROOT)
    defaults = config['constructor_defaults']
    assert {key: entry['value'] for key, entry in defaults['OrientationDiffusion'].items()} == {
        'noise_steps': 100, 'noise_start': 1e-4, 'noise_end': 0.1,
        'coupling_start': 3e-5, 'coupling_end': 0.03, 'img_size': 32, 'device': 'cuda'}
    assert {key: entry['value'] for key, entry in defaults['UNet'].items()} == {
        'c_in': 3, 'c_out': 3, 'time_dim': 256, 'img_size': 32, 'device': 'cuda'}
    assert {key: entry['value'] for key, entry in config['launch_args'].items()} == {
        'run_name': 'OrientationCIFAR10', 'dataset_name': 'cifar', 'epochs': 1000,
        'batch_size': 128, 'image_size': 32, 'patch_size': 8, 'dataset_path': '/home/',
        'device': 'cuda', 'lr': 1e-4}
    assert config['train_dsm_ema'][0]['value'] == 0.995
    assert config['checkpoint_default'] == 'models/OrientationCIFAR10/ema_ckpt.pt'
    assert config['checkpoint_evidence'][0]['line'] > 0
    assert config['sample_schedule']['expression_matched'] is True
    assert config['sample_schedule']['schedule_entries_default'] == 100
    assert config['sample_schedule']['updates_default'] == 99
    assert config['sample_schedule']['evidence'][0]['line'] == 158
    for entries in defaults.values():
        for entry in entries.values():
            assert entry['file'] in ('train_orientation_diffusion.py', 'modules.py')
            assert entry['line'] > 0
            assert entry['status'] == 'literal'
    assert kod.manifest(KOD_ROOT)['source_configuration'] == config


@requires_kod
def test_kod_missing_imports_and_periodic_encoding():
    audit = kod.structure_audit(KOD_ROOT)
    assert audit['missing_local_imports'] == ['patch_ae', 'two_dim']
    assert audit['missing_local_import_evidence']['two_dim'][0]['file'] == 'utils.py'
    assert audit['training_script_runnable_as_published'] is False
    assert audit['runtime_executed'] is False
    assert audit['score_coordinatewise_periodic_encoding'] is True
    evidence = audit['score_periodic_encoding_evidence']
    assert evidence['unet_input'][0]['line'] == 351
    assert evidence['angle_space_projection']['line'] == 86
    assert evidence['maxpool']['line'] == 103
    assert audit['conditional_lift_requires_separate_audit'] is True
    assert audit['smooth_theorem_applicability'] is None
    assert 'C1' in audit['smoothness_caveats'][0]
    assert not any('not shown to be periodic' in reason
                   for reason in audit['periodic_identity_lift_reasons'])


@requires_kod
def test_kod_dependency_versions_are_measured_metadata():
    import importlib.metadata

    diagnostics = kod.dependency_diagnostics(KOD_ROOT)
    dependencies = diagnostics['third_party_imports']
    assert {'torch', 'torchvision', 'PIL', 'numpy', 'matplotlib', 'tqdm', 'tensorboard',
            'einops', 'pytorch_fid', 'lmdb', 'h5py', 'xarray'} <= dependencies.keys()
    assert 'two_dim' not in dependencies
    assert 'os' not in dependencies
    assert dependencies['h5py']['evidence'][0]['file'] == 'nse_pde.py'
    assert dependencies['pytorch_fid']['evidence'][0]['file'] == 'fid_evaluation.py'
    for entry in dependencies.values():
        assert entry['evidence']
        for distribution, measured in entry['distributions'].items():
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                assert measured == {'installed': False, 'version': None}
            else:
                assert measured == {'installed': True, 'version': version}


@pytest.mark.parametrize('steps,channels', [(7, 1), (13, 5)])
def test_kod_configuration_follows_source_ast(tmp_path, steps, channels):
    train = f'''from patch_ae import *
class OrientationDiffusion:
    def __init__(self, noise_steps={steps}, noise_end=dynamic(), *, device='cpu'):
        pass
    def sample(self):
        for i in reversed(range(1, self.noise_steps)):
            pass
def launch():
    args.run_name = 'changed'
    args.epochs = {steps * 10}
    args.device = choose_device()
def train_dsm(args):
    ema = EMA(0.9)
    path = os.path.join('models', args.run_name, 'ema_ckpt.pt')
'''
    (tmp_path / 'train_orientation_diffusion.py').write_text(train)
    (tmp_path / 'modules.py').write_text(
        f'class UNet:\n    def __init__(self, c_in={channels}, c_out={channels * 2}):\n        pass\n')
    (tmp_path / 'utils.py').write_text('from two_dim import two_dim_ds\n')
    config = kod.source_configuration(tmp_path)
    assert config['constructor_defaults']['OrientationDiffusion']['noise_steps']['value'] == steps
    assert config['constructor_defaults']['OrientationDiffusion']['noise_end']['status'] == 'skipped_non_literal'
    assert 'value' not in config['constructor_defaults']['OrientationDiffusion']['noise_end']
    assert config['constructor_defaults']['OrientationDiffusion']['device']['value'] == 'cpu'
    assert config['constructor_defaults']['UNet']['c_in']['value'] == channels
    assert config['constructor_defaults']['UNet']['c_out']['value'] == channels * 2
    assert config['launch_args']['epochs']['value'] == steps * 10
    assert config['launch_args']['device']['status'] == 'skipped_non_literal'
    assert config['checkpoint_default'] == 'models/changed/ema_ckpt.pt'
    assert config['train_dsm_ema'][0]['value'] == 0.9
    assert config['sample_schedule']['updates_default'] == steps - 1
    (tmp_path / 'train_orientation_diffusion.py').write_text(
        train.replace('range(1, self.noise_steps)', 'range(2, self.noise_steps)'))
    changed = kod.source_configuration(tmp_path)['sample_schedule']
    assert changed['expression_matched'] is False
    assert changed['updates_default'] is None
    (tmp_path / 'patch_ae.py').write_text('')
    diagnostics = kod.dependency_diagnostics(tmp_path)
    assert diagnostics['missing_local_imports'] == ['two_dim']
    assert diagnostics['training_script_runnable_as_published'] is False
    (tmp_path / 'two_dim.py').write_text('')
    diagnostics = kod.dependency_diagnostics(tmp_path)
    assert diagnostics['missing_local_imports'] == []
    assert diagnostics['training_script_runnable_as_published'] is None
    assert diagnostics['runtime_executed'] is False


def test_config_rejects_unknown_fields(tmp_path):
    base = {'experiment': 'EXT', 'model': 'kod', 'output_root': str(tmp_path), 'seed': 1,
            'device': 'cpu', 'kod_root': '/tmp/does-not-exist'}
    import yaml

    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump({**base, 'unexpected': 1}))
    with pytest.raises(ValueError):
        load_config(path)
    path.write_text(yaml.safe_dump(base))
    assert load_config(path)['model'] == 'kod'


def test_config_hash_is_order_independent(tmp_path):
    first = {'b': 1, 'a': 2}
    second = {'a': 2, 'b': 1}
    assert config_hash(first) == config_hash(second)


def test_completed_result_rejects_tampered_artifact(tmp_path):
    task_dir = tmp_path / 'task'
    task_dir.mkdir()
    artifact = task_dir / 'witness.npy'
    np.save(artifact, np.zeros(3))
    import hashlib

    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    result = {'task_key': 'k', 'status': 'completed', 'artifacts': [{'name': 'witness.npy', 'sha256': digest}]}
    path = task_dir / 'result.json'
    path.write_text(json.dumps(result))
    assert completed_result(path, 'k', task_dir)[0] is not None
    np.save(artifact, np.ones(3))
    assert completed_result(path, 'k', task_dir)[0] is None
    assert completed_result(path, 'other', task_dir)[0] is None
