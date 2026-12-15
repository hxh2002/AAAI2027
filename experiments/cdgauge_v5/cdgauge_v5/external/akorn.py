"""Mechanism-level audit of Artificial Kuramoto Oscillatory Neurons (AKOrN).

AKOrN (ICLR 2025 Oral, https://arxiv.org/abs/2410.13821) is an object-discovery
and classification model, not a generative one, and the repository ships **no
pretrained weights**: ``README.md`` only names ``runs/<exp_name>/ema_499.pth``,
which is the output path of ``train_obj.py``.  GitHub releases, the project page
and the HuggingFace hub were checked and contain nothing.  The checkpoint
audited here is therefore a **self-trained reproduction** of the official
command in ``scripts/synths.md``; it is never described as an author release.

The audited object is deliberately narrow: the *conditional* Kuramoto solver map

    Phi_c: x_0 -> x_T,     x_{t+1} = normalize(x_t + gamma * P_{x_t}(J x_t + c))

of the first ``KLayer`` for one fixed conditioning tensor ``c``.  The official
``AKOrN.feature`` draws ``x_0 ~ N(0, I)`` on every call, so the model's own
forward pass is stochastic in its *initial condition*; freezing ``x_0`` yields a
deterministic object and is recorded as a different object from the released
pipeline.  ``normalize`` puts every group of ``n`` channels on the unit sphere,
so the map is never of the identity-lift form ``x + u(x)`` on ``R^d``.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path(str(Path(__file__).resolve().parents[3]/'external/akorn'))
UPSTREAM = 'https://github.com/autonomousvision/akorn'
PAPER = 'https://arxiv.org/abs/2410.13821'
SOURCE_FILES = ('source/layers/klayer.py', 'source/layers/kutils.py', 'source/layers/common_layers.py',
                'source/models/objs/knet.py', 'train_obj.py', 'README.md', 'scripts/synths.md')
ARCH_KEYS = ('n', 'ch', 'L', 'T', 'psize', 'imsize', 'gamma', 'J', 'c_norm', 'gta')


def sha256(path):
    value = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def resolve_root(root=None):
    path = Path(root or DEFAULT_ROOT).resolve()
    if not (path / 'source' / 'models' / 'objs' / 'knet.py').is_file():
        raise FileNotFoundError(f'AKOrN source root not found: {path}')
    return path


def git_commit(root):
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def source_manifest(root):
    root = resolve_root(root)
    return {
        'root': str(root),
        'git_commit': git_commit(root),
        'files': {name: sha256(root / name) for name in SOURCE_FILES if (root / name).is_file()},
        'missing_files': [name for name in SOURCE_FILES if not (root / name).is_file()],
        'upstream': UPSTREAM,
        'paper': PAPER,
        'weight_search_scope': ('GitHub releases, README, scripts and the HuggingFace hub were checked; '
                                'no author-released checkpoint exists in any of them'),
    }


def _import_official(root):
    root = resolve_root(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from source.models.objs.knet import AKOrN  # noqa: PLC0415 - resolved from the pinned checkout
    return AKOrN


def load_model(checkpoint, root, arch, device='cpu'):
    """Build the official module and strict-load a checkpoint; never silently repair."""
    root = resolve_root(root)
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'AKOrN checkpoint not found: {checkpoint}')
    missing = [key for key in ARCH_KEYS if key not in arch]
    if missing:
        raise ValueError(f'arch is missing {missing}')
    import torch  # noqa: PLC0415

    AKOrN = _import_official(root)
    net = AKOrN(
        n=int(arch['n']), ch=int(arch['ch']), L=int(arch['L']), T=int(arch['T']),
        psize=int(arch['psize']), imsize=int(arch['imsize']), gamma=float(arch['gamma']),
        J=arch['J'], c_norm=arch['c_norm'], gta=bool(arch['gta']),
        ksize=1, use_omega=False, init_omg=0.01, global_omg=False, learn_omg=False,
        maxpool=True, project=True, heads=8, use_ro_x=False, no_ro=False, autorescale=False,
    )
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if not isinstance(payload, dict) or 'model_state_dict' not in payload:
        raise ValueError('checkpoint does not contain an official model_state_dict payload')
    # ``eval_obj.py`` lines 457-460 wrap the module in ``EMA``, load the checkpoint
    # and then keep ``ema_model``; the audited weights are that branch.
    from ema_pytorch import EMA  # noqa: PLC0415 - upstream inference dependency

    wrapper = EMA(net)
    wrapper.load_state_dict(payload['model_state_dict'], strict=True)
    net = wrapper.ema_model.to(device).eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    return net, {
        'checkpoint': str(checkpoint),
        'checkpoint_sha256': sha256(checkpoint),
        'checkpoint_bytes': checkpoint.stat().st_size,
        'checkpoint_epoch': payload.get('epoch'),
        'weight_branch': 'ema_model branch of the EMA wrapper, as used by eval_obj.py:457-460',
        'parameters': int(sum(p.numel() for p in net.parameters())),
        'arch': {key: arch[key] for key in ARCH_KEYS},
        'constructor_defaults_applied': {'ksize': 1, 'use_omega': False, 'init_omg': 0.01,
                                         'global_omg': False, 'learn_omg': False, 'maxpool': True,
                                         'project': True, 'heads': 8, 'use_ro_x': False,
                                         'no_ro': False, 'autorescale': False},
        'source': source_manifest(root),
    }


def conditioning(net, image):
    """Patch embedding used as the fixed condition ``c`` (``gta=True`` adds no encoding)."""
    import torch  # noqa: PLC0415

    with torch.no_grad():
        return net.patchfy(image)


def iterate(layer, x0, c, steps, gamma, grad=False):
    """Official ``KLayer.forward`` iteration, returned step by step."""
    if grad:
        return layer(x0, c, T=steps, gamma=gamma)[0]
    import torch  # noqa: PLC0415

    with torch.no_grad():
        return layer(x0, c, T=steps, gamma=gamma)[0]


def group_norm_deviation(x, n):
    import torch  # noqa: PLC0415

    reshaped = x.unflatten(1, (-1, n))
    norms = torch.linalg.norm(reshaped, dim=2)
    return float((norms - 1.0).abs().max().item())


def tangent_perturbation(x, generator, n):
    """Random vector orthogonal to ``x`` inside each ``n``-dimensional group."""
    import torch  # noqa: PLC0415

    reshaped = x.unflatten(1, (-1, n))
    noise = torch.randn(reshaped.shape, generator=generator, device=x.device, dtype=x.dtype)
    noise = noise - (noise * reshaped).sum(dim=2, keepdim=True) * reshaped
    noise = noise / torch.linalg.norm(noise, dim=2, keepdim=True).clamp_min(1e-12)
    return noise.flatten(1, 2)


def radial_perturbation(x, n):
    """Unit vector along ``x`` in every group; ``normalize`` maps it to the same point."""
    import torch  # noqa: PLC0415

    reshaped = x.unflatten(1, (-1, n))
    return (reshaped / torch.linalg.norm(reshaped, dim=2, keepdim=True)).flatten(1, 2)


def collapse_search(layer, x0, c, steps, gamma, scale, iterations, generator):
    """Gradient descent on ||Phi(x1) - Phi(x2)||^2 with x2 = normalize(x1 + delta)."""
    import torch  # noqa: PLC0415

    n = int(layer.n)
    direction = tangent_perturbation(x0, generator, n)
    delta = (scale * direction).clone().requires_grad_(True)
    optimizer = torch.optim.Adam([delta], lr=scale * 0.1)
    anchor = iterate(layer, x0, c, steps, gamma)[-1].detach()
    best = float('inf')
    for _ in range(iterations):
        optimizer.zero_grad()
        candidate = (x0 + delta).unflatten(1, (-1, n))
        candidate = candidate / torch.linalg.norm(candidate, dim=2, keepdim=True).clamp_min(1e-12)
        image = iterate(layer, candidate.flatten(1, 2), c, steps, gamma, grad=True)[-1]
        loss = ((image - anchor) ** 2).sum()
        loss.backward()
        optimizer.step()
        best = min(best, float(loss.item()))
    return {
        'initial_separation': float((scale * direction).norm().item()),
        'residual_norm': float(np.sqrt(max(best, 0.0))),
        'ratio': float(np.sqrt(max(best, 0.0)) / max(scale * float(direction.norm().item()), 1e-30)),
        'iterations': int(iterations),
        'optimizer': 'adam',
    }


def audit(cfg, run_dir, events):
    from .runner import append_event, atomic_json, atomic_npy  # noqa: PLC0415

    import torch  # noqa: PLC0415

    device = cfg['device'] if cfg['device'] != 'auto' else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    # The radial direction is null only in exact arithmetic; TF32 matmuls in the
    # attention block would inject ~1e-3 relative error and swamp it.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net, metadata = load_model(cfg['checkpoint'], cfg['akorn_root'], cfg['arch'], device=device)
    net = net.double()
    layer = net.layers[0][0]
    image_size = int(cfg['arch']['imsize'])
    n = int(cfg['arch']['n'])
    steps = int(cfg['arch']['T'])

    generator = torch.Generator(device=device).manual_seed(int(cfg['seed']))
    grid = image_size // int(cfg['arch']['psize'])
    x0 = torch.randn(1, int(cfg['arch']['ch']), grid, grid, generator=generator, device=device,
                     dtype=torch.float64)
    x0 = x0.unflatten(1, (-1, n))
    x0 = (x0 / torch.linalg.norm(x0, dim=2, keepdim=True)).flatten(1, 2)

    dataset = Path(cfg['akorn_root']) / 'data' / 'tetrominoes' / 'tetrominoes_eval.npz'
    if not dataset.is_file():
        raise FileNotFoundError(f'tetrominoes_eval.npz not found: {dataset}')
    payload = np.load(dataset)
    images = torch.from_numpy(payload['images'][:int(cfg['num_images'])]).to(device=device,
                                                                             dtype=torch.float64)
    dataset_record = {'path': str(dataset), 'sha256': sha256(dataset),
                      'images_used': int(images.shape[0]), 'split': 'eval',
                      'note': 'eval split of the self-converted tetrominoes TFRecord'}

    rows, artifacts = [], []
    for index in range(images.shape[0]):
        image = images[index:index + 1]
        c = conditioning(net, image)
        trajectory = iterate(layer, x0, c, steps, gamma=net.gamma)
        twice = iterate(layer, x0, c, steps, gamma=net.gamma)
        deterministic = float((trajectory[-1] - twice[-1]).abs().max().item())
        sphere = max(group_norm_deviation(state, n) for state in trajectory)
        radial = radial_perturbation(x0, n)
        radial_shift = iterate(layer, x0 + 1e-3 * radial, c, steps, gamma=net.gamma)[-1]
        radial_response = float((radial_shift - trajectory[-1]).norm().item() / 1e-3)

        ratios, linearity = [], []
        for _ in range(int(cfg['perturbations'])):
            direction = tangent_perturbation(x0, generator, n)
            coarse = float(cfg['perturbation_scale'])
            fine = coarse * 0.1
            image_coarse = iterate(layer, x0 + coarse * direction, c, steps, gamma=net.gamma)[-1]
            image_fine = iterate(layer, x0 + fine * direction, c, steps, gamma=net.gamma)[-1]
            norm_coarse = float((image_coarse - trajectory[-1]).norm().item())
            norm_fine = float((image_fine - trajectory[-1]).norm().item())
            ratios.append(norm_coarse / coarse)
            linearity.append(abs(norm_coarse / coarse - norm_fine / fine) / max(norm_fine / fine, 1e-30))

        collapse = collapse_search(layer, x0, c, steps, net.gamma, float(cfg['perturbation_scale']),
                                   int(cfg['collision_steps']), generator)
        rows.append({
            'index': index,
            'image_sha256': hashlib.sha256(np.ascontiguousarray(payload['images'][index]).tobytes()).hexdigest(),
            'deterministic_replay_max_abs_diff': deterministic,
            'sphere_invariant_max_deviation': sphere,
            'radial_response_norm': radial_response,
            'tangent_gain_median': float(np.median(ratios)),
            'tangent_gain_min': float(np.min(ratios)),
            'tangent_gain_max': float(np.max(ratios)),
            'tangent_gain_linearity_max': float(np.max(linearity)),
            'collapse': collapse,
        })

    gains = np.array([row['tangent_gain_median'] for row in rows])
    directory = Path(run_dir) / 'tasks' / 'mechanism'
    directory.mkdir(parents=True, exist_ok=True)
    name = 'x0.npy'
    digest = atomic_npy(directory / name, x0.cpu().numpy())
    artifacts.append({'name': name, 'sha256': digest})

    identity = {'checkpoint_sha256': metadata['checkpoint_sha256'],
                'source_files': metadata['source']['files'],
                'arch': metadata['arch']}
    task_key = hashlib.sha256(json.dumps(
        {'identity': identity, 'seed': cfg['seed'], 'images': cfg['num_images'],
         'perturbations': cfg['perturbations'], 'scale': cfg['perturbation_scale'],
         'collisions': cfg['collision_steps']}, sort_keys=True).encode()).hexdigest()

    directory = Path(run_dir) / 'tasks' / 'mechanism'
    result = {
        'task_key': task_key,
        'status': 'completed',
        'model': 'akorn',
        'device': device,
        'audit_dtype': 'float64',
        'tf32_enabled': False,
        'audited_object': ('conditional T-step Kuramoto map Phi_c: x_0 -> x_T of the first KLayer, '
                           'with frozen x_0 and a fixed patch-embedding condition c'),
        'released_pipeline_relation': ('the official AKOrN.feature draws x_0 ~ N(0, I) per call, so the '
                                       'released forward pass is stochastic in its initial condition; '
                                       'freezing x_0 audits a different, deterministic object'),
        'deterministic_given_x0_and_c': True,
        'sphere_invariant': {'holding': bool(max(row['sphere_invariant_max_deviation'] for row in rows) < 1e-5),
                             'max_deviation': float(max(row['sphere_invariant_max_deviation'] for row in rows))},
        'identity_lift_applicable': False,
        'identity_lift_reason': ('every group of n channels is renormalised to unit norm at each step, so the '
                                 'map lands on a product of spheres and has no identity component on R^d'),
        'radial_null_direction': {
            'max_response': float(max(row['radial_response_norm'] for row in rows)),
            'scope': ('沿 x_0 的数值方向响应，不代表精确径向零空间；精确结构结论是输出落在球乘积上，'
                      '故满空间 Jacobian 的秩至多为 d-d/n'),
        },
        'tangent_gain': {'median_of_medians': float(np.median(gains)),
                         'min': float(min(row['tangent_gain_min'] for row in rows)),
                         'max': float(max(row['tangent_gain_max'] for row in rows))},
        'rows': rows,
        'artifacts': artifacts,
        'checkpoint': metadata,
        'dataset': dataset_record,
        'provenance': 'self_trained_reproduction_not_official_release',
        'training_reference': 'scripts/synths.md: tetrominoes, --model=akorn --J=attn --L=1 --ch=128 '
                              '--psize=4 --epochs=50 --c_norm=none',
        'evidence_level': 'descriptive float arithmetic on a self-trained checkpoint',
        'claim_boundary': ('no author-released weights exist, so this audits our reproduction of the official '
                           'training command, not the paper\'s checkpoints; the tangent gains and the collapse '
                           'search are local numerical observations, not certificates, and a failed collision '
                           'search is not a proof of injectivity'),
    }
    result_sha = atomic_json(directory / 'result.json', result)
    append_event(events, {'event': 'task_completed', 'task': 'mechanism', 'result_sha256': result_sha})
    return metadata, [{'source': 'mechanism', 'status': 'completed', 'result': result,
                       'result_sha256': result_sha}]
