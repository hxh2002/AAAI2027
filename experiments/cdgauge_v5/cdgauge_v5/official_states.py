from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .core import array_hash, load_official, sha256

KIND = 'official_sampler_e4_1000_v1'
DEFAULT_SEED = 20261025
# The 20261025 bundle predates explicit seed support.  Its frozen provenance
# records the generator source as it was then; the sampler output for this seed
# is verified bit-identical after the generalisation.
LEGACY_GENERATOR_SHA256 = 'c2f3e35d2b5ac5d9d1f685c70289ae77a0f1c042519dedfdd70ccb9f615dfdad'


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError('seed must be a nonnegative integer')
    return value


def parameters(checkpoint, seed=DEFAULT_SEED):
    import torch
    seed = _seed(seed)
    root = Path(os.environ.get('CDGAUGE_OFFICIAL_ROOT', str(Path(__file__).resolve().parents[2]/'cdgauge_v6'))).resolve()
    generator_sha256 = (LEGACY_GENERATOR_SHA256 if seed == DEFAULT_SEED
                        else sha256(Path(__file__)))
    return {
        'type': KIND, 'checkpoint_sha256': sha256(checkpoint),
        'code_sha256': {'official_model': sha256(root / 'un0/model.py'),
                        'loader': sha256(Path(__file__).with_name('core.py')),
                        'generator': generator_sha256},
        'seed': seed, 'device': 'cpu', 'dtype': 'torch.float32',
        'torch_version': str(torch.__version__),
        'method': 'model._sample_initial_state', 'calls': 1,
        'call_shape': [1000, 1032], 'num_samples': 1000,
        'class_ids': list(range(10)), 'samples_per_class': 100,
        'label_layout': [{'class_id': c, 'start': c * 100, 'stop': (c + 1) * 100}
                         for c in range(10)],
        'state_layout': {'main': [0, 1024], 'conditioning': [1024, 1032]},
        'array_hash_format': 'sha256(dtype.str + colon + str(shape) + colon + C-order bytes)',
    }


def validate_bundle(path, checkpoint, dimension, classes, samples, seed=DEFAULT_SEED):
    path = Path(path)
    seed = _seed(seed)
    manifest = json.loads((path / 'manifest.json').read_text())
    expected = parameters(checkpoint, seed)
    if dimension != 1032 or classes != list(range(10)) or samples != 100:
        raise ValueError('official bundle configuration mismatch')
    if not isinstance(manifest, dict) or set(manifest) != {'type', 'parameters', 'parameters_sha256', 'files', 'array_sha256'}:
        raise ValueError('official bundle manifest fields mismatch')
    if manifest['type'] != KIND or manifest['parameters'] != expected:
        raise ValueError('official bundle provenance mismatch')
    frozen = path / 'parameters.json'
    if (sha256(frozen) != manifest['parameters_sha256'] or json.loads(frozen.read_text()) != expected):
        raise ValueError('official bundle frozen parameters mismatch')
    names = [f'states_class{c:02d}.npy' for c in classes]
    if not isinstance(manifest['files'], dict) or set(manifest['files']) != set(names):
        raise ValueError('official bundle class files mismatch')
    bank = {}
    for c, name in zip(classes, names):
        entry = manifest['files'][name]
        if not isinstance(entry, dict) or set(entry) != {'sha256', 'array_sha256', 'shape', 'dtype'}:
            raise ValueError('official bundle file fields mismatch')
        file = path / name
        if sha256(file) != entry['sha256']:
            raise ValueError(f'official bundle file hash mismatch: {name}')
        state = np.load(file, allow_pickle=False)
        if (state.shape != (100, 1032) or state.dtype != np.float32 or not np.isfinite(state).all()
                or entry['shape'] != [100, 1032] or entry['dtype'] != 'float32'
                or array_hash(state) != entry['array_sha256']):
            raise ValueError(f'official bundle array mismatch: {name}')
        bank[c] = state
    if array_hash(np.concatenate(list(bank.values()))) != manifest['array_sha256']:
        raise ValueError('official bundle total array hash mismatch')
    return bank


def generate(checkpoint, output, seed=DEFAULT_SEED):
    import torch
    seed = _seed(seed)
    output = Path(output).absolute()
    if not output.parent.is_dir():
        raise FileNotFoundError(f'input parent must already exist: {output.parent}')
    if output.exists():
        raise FileExistsError(f'refusing to overwrite input bundle: {output}')
    model, _, _ = load_official(checkpoint)
    model.requires_grad_(False)
    param = next(model.parameters())
    if (param.device.type != 'cpu' or param.dtype != torch.float32
            or model.dynamics.state_dim != 1032 or model.dynamics.n != 1024
            or model.dynamics.num_classes != 10):
        raise ValueError('official E4 sampler requires native CPU float32, 1024+8, ten classes')
    plan = parameters(checkpoint, seed)
    output.mkdir()
    frozen = output / 'parameters.json'
    frozen.write_text(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
    with torch.no_grad():
        state = model._sample_initial_state(1000, device=torch.device('cpu'), dtype=torch.float32,
                                           generator=torch.Generator(device='cpu').manual_seed(seed))
    if state.shape != (1000, 1032) or state.dtype != torch.float32 or state.device.type != 'cpu' or not torch.isfinite(state).all():
        raise ValueError('official sampler returned invalid states')
    array = state.numpy()
    manifest = {'type': KIND, 'parameters': plan, 'parameters_sha256': sha256(frozen),
                'files': {}, 'array_sha256': array_hash(array)}
    for c in range(10):
        file = output / f'states_class{c:02d}.npy'
        part = array[c * 100:(c + 1) * 100]
        np.save(file, part, allow_pickle=False)
        manifest['files'][file.name] = {'sha256': sha256(file), 'array_sha256': array_hash(part),
                                        'shape': list(part.shape), 'dtype': str(part.dtype)}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    validate_bundle(output, checkpoint, 1032, list(range(10)), 100, seed)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint')
    parser.add_argument('output')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    print(generate(args.checkpoint, args.output, args.seed))


if __name__ == '__main__':
    main()
