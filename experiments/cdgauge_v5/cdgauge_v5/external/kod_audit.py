"""Determinant-sign audit of the KOD sampler on a frozen-noise lift.

The released ``sample`` routine is a stochastic kernel: it draws a fresh
``w ~ N(0, I)`` at each of the 99 steps.  Freezing the noise sequence and the
initial state yields the deterministic map audited here.  Because the frozen
noise is added, never multiplied by a state-dependent quantity, freezing changes
no derivative; it only fixes the trajectory along which the Jacobian is
evaluated.

The map is an identity lift on ``T^3072`` (the score consumes ``cos``/``sin`` of
the state, the coupling uses ``sin`` of phases), so the lift to ``R^3072`` with
``phase_modulate`` removed is proper and of degree one.  Degree one does not by
itself forbid folding: with a finite 99-step Euler-type discretisation a
negative determinant remains possible, which is exactly what this task screens.

``coarsen=k`` is an explicit intervention: it keeps every k-th step of the
schedule and multiplies the drift coefficients by ``k`` (noise by ``sqrt(k)``),
i.e. a genuinely coarser discretisation, not the released configuration.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np


def _sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def initial_state(diffusion, seed, device, dtype):
    """The released Von Mises initialisation, drawn on CPU for reproducibility."""
    import torch

    concentration = ((0.50 + 1.5) * diffusion.coupling_st[-1]) / (0.5 * diffusion.noise_st[-1] ** 2)
    torch.manual_seed(seed)
    dist = torch.distributions.VonMises(torch.tensor([0.0]), torch.tensor([float(concentration)]))
    # ``sample`` returns sample_shape + batch_shape(1,) + event_shape(), so the
    # released ``.squeeze()`` drops the trailing singleton as well.
    sample = dist.sample((1, 3, 32, 32)).squeeze().unsqueeze(0)
    return sample.to(device=device, dtype=dtype)


def noise_sequence(seed, count, device, dtype):
    import torch

    generator = torch.Generator().manual_seed(seed + 1)
    return [torch.randn((1, 3, 32, 32), generator=generator, dtype=torch.float64).to(device=device)
            for _ in range(count)]


def audit(cfg, run_dir, events):
    import torch

    from . import kod_sampler

    device = cfg['device'] if cfg['device'] != 'auto' else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float64
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    metadata, model_meta = _load(cfg, kod_sampler, device, dtype)
    tasks = []
    for coarsen in [int(value) for value in cfg['coarsen']]:
        name = f'coarsen_{coarsen:02d}'
        task_dir = run_dir / 'tasks' / name
        task_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        result = _audit_one(cfg, coarsen, metadata, model_meta, kod_sampler, device, dtype, task_dir, events, name)
        result['wall_time_seconds'] = time.time() - started
        result['task_key'] = name
        result['task_dir'] = str(task_dir)
        (task_dir / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True))
        tasks.append({'source': name, 'status': 'completed', 'result': result,
                      'result_sha256': hashlib.sha256((task_dir / 'result.json').read_bytes()).hexdigest()})
    return metadata, tasks


def _load(cfg, kod_sampler, device, dtype):
    import torch

    modules, training = kod_sampler.import_upstream(cfg['kod_root'], cfg['shim_root'])
    model = modules.UNet(img_size=32).to(device)
    payload = torch.load(cfg['checkpoint'], map_location=device)
    if isinstance(payload, dict) and isinstance(payload.get('model'), dict):
        payload = payload['model']
    model.load_state_dict(payload, strict=True)
    model.eval().requires_grad_(False)
    model.forward = kod_sampler.dtype_faithful_forward.__get__(model, type(model))
    model = model.to(dtype)
    diffusion = training.OrientationDiffusion(img_size=32, device='cpu')
    metadata = {
        'model': 'kod_sampler',
        'audited_object': ('frozen-noise conditional 99-step map x_0 -> x_99 of the released '
                           'OrientationDiffusion sampler, lifted from T^3072 to R^3072'),
        'released_pipeline_relation': ('the released sample() redraws w ~ N(0, I) at every step, so the '
                                       'released routine is a stochastic kernel rather than a map; the '
                                       'frozen-noise map is a separate deterministic object'),
        'noise_freezing_effect_on_jacobian': ('none: the frozen noise enters additively and never multiplies '
                                              'a state-dependent term, so it only selects the evaluation '
                                              'trajectory'),
        'identity_lift_applicable': True,
        'identity_lift_reason': ('UNet.forward consumes cat([cos x, sin x]), angle_space projects the score '
                                 'with sin/cos, and the Kuramoto coupling is sin of phases; the displacement '
                                 'is therefore 2*pi-periodic and bounded, so the lift is proper with degree 1'),
        'deterministic_given_x0_and_noise': True,
        'audit_dtype': 'float64',
        'tf32_enabled': False,
        'state_dimension': 3072,
        'checkpoint': {
            'path': str(cfg['checkpoint']),
            'checkpoint_sha256': kod_sampler_hash(cfg['checkpoint']),
            'parameters': int(sum(p.numel() for p in model.parameters())),
        },
        'source': {
            'repository': 'https://github.com/KingJamesSong/OrientationDiffusion',
            'kod_root': str(cfg['kod_root']),
            'shim_root': str(cfg['shim_root']),
        },
        'provenance': 'self_trained_reproduction_not_official_release',
        'harness_intervention': ('patch_ae and two_dim are absent from the release; import-only shims that '
                                 'export no symbols are placed on PYTHONPATH, so any real use fails loudly'),
        'evidence_level': 'descriptive float arithmetic on a self-trained checkpoint',
        'claim_boundary': ('no author-released checkpoint exists, so this audits our reproduction of the '
                           'official script; determinant signs are not interval certificates; a positive '
                           'sign in this sample says nothing about global injectivity, and coarsen>1 is an '
                           'intervention, not the released configuration'),
    }
    return metadata, {'modules': modules, 'training': training, 'model': model, 'diffusion': diffusion}


def kod_sampler_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _audit_one(cfg, coarsen, metadata, model_meta, kod_sampler, device, dtype, task_dir, events, name):
    import torch

    model = model_meta['model']
    sampler = kod_sampler.FrozenSampler(model, model_meta['diffusion'],
                                        model_meta['training'].angle_space, device, dtype)
    indices = sampler.indices(coarsen)
    count = int(cfg['num_states'])
    rows, witnesses = [], []
    started = time.time()
    for state_index in range(count):
        seed = int(cfg['seed']) + 1000 * state_index
        x0 = initial_state(model_meta['diffusion'], seed, device, dtype)
        noises = noise_sequence(seed, len(indices), device, dtype)
        states = sampler.trajectory(x0, noises, coarsen=coarsen)
        order = [float(sampler.displacement(state)[1].min()) for state in states]
        signs, logabs, step_rows = [], [], []
        for position, (index, noise) in enumerate(zip(indices, noises)):
            matrix = sampler.step_jacobian(states[position], index, noise,
                                           chunk_size=int(cfg['chunk_size']), coarsen=coarsen)
            sign, logabsdet = torch.linalg.slogdet(matrix)
            signs.append(int(sign.item()))
            logabs.append(float(logabsdet.item()))
            step_rows.append({'step': int(index), 'sign': int(sign.item()),
                              'logabsdet': float(logabsdet.item())})
            if int(sign.item()) < 0:
                stem = f'witness_state_{state_index:03d}_step_{index:03d}'
                np.save(task_dir / f'{stem}.npy', states[position].detach().cpu().numpy())
                np.save(task_dir / f'{stem}_jacobian.npy', matrix.detach().cpu().numpy())
                witnesses.append({'state_index': state_index, 'step': int(index),
                                  'logabsdet': float(logabsdet.item()),
                                  'state_file': f'{stem}.npy',
                                  'jacobian_file': f'{stem}_jacobian.npy',
                                  'evidence_level': 'numerical_candidate_with_saved_jacobian'})
            del matrix
        terminal_sign = int(np.prod(signs))
        rows.append({
            'state_index': state_index,
            'seed': seed,
            'initial_state_sha256': _sha(x0.detach().cpu().numpy()),
            'noise_sha256': _sha(torch.stack([item.reshape(-1) for item in noises]).cpu().numpy()),
            'steps': len(indices),
            'negative_steps': int(sum(1 for value in signs if value < 0)),
            'terminal_sign': terminal_sign,
            'terminal_logabsdet': float(sum(logabs)),
            'logabsdet_min_step': float(min(logabs)),
            'order_parameter_min': float(min(order)),
            'first_step': {key: step_rows[0][key] for key in ('step', 'sign', 'logabsdet')},
            'last_step': {key: step_rows[-1][key] for key in ('step', 'sign', 'logabsdet')},
            'step_rows': step_rows if len(step_rows) <= 200 else step_rows[:100] + step_rows[-100:],
        })
        with open(events, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps({'event': 'state_done', 'task': name, 'state_index': state_index,
                                     'negative_steps': rows[-1]['negative_steps'],
                                     'elapsed_seconds': time.time() - started}, sort_keys=True) + '\n')
        del states, noises

    negatives = sum(row['negative_steps'] for row in rows)
    return {
        'status': 'completed',
        'coarsen': coarsen,
        'released_configuration': coarsen == 1,
        'states': count,
        'steps_per_state': len(indices),
        'counts': {'negative_steps': negatives,
                   'states_with_negative_step': int(sum(1 for row in rows if row['negative_steps'])),
                   'state_count': count},
        'rows': rows,
        'negative_witnesses': witnesses,
        'checkpoint_sha256': metadata['checkpoint']['checkpoint_sha256'],
        'evidence_level': metadata['evidence_level'],
        'claim_boundary': metadata['claim_boundary'],
    }
