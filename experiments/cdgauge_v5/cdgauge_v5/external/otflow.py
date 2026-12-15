"""OT-Flow (AAAI 2021) released MINIBOONE checkpoint as an external audit object.

The audited map is the *official released* fixed-step RK4 map that
``evaluateLargeOTflow.py`` uses to integrate the trained potential network.
Two details of the official code are reproduced deliberately and recorded:

1. ``stepRK4`` in ``src/OTFlowProblem.py`` reuses the second stage value when
   forming the third stage argument.  The audited program keeps that behaviour;
   replacing it with a textbook RK4 stage would audit a different map.
2. ``odefun`` integrates three auxiliary quantities (log-determinant, transport
   cost, HJB residual) next to the 43 coordinates.  Those quantities never feed
   back into the position update, so the position map is an autonomous map on
   ``R^43``.  Parity against the official integrator is checked at run time.

The potential has the form

    Phi(x, t) = w' N(x, t) + 0.5 [x; t]' A'A [x; t] + b'[x; t] + c,

so the velocity is ``B x + u(x, t)`` with ``B = -A_x'A_x / alph0`` and ``u``
bounded because ``N`` uses the antiderivative of tanh.  ``B`` is low rank and
singular, but one RK4 step multiplies ``x`` by ``P4(h B)`` where
``24 P4(z) = (z^2 + 2z)^2 + 8 (z + 3/2)^2 + 6 > 0`` for every real ``z``.
This is recorded as a structural fact about the official update, not as a
numerical certificate of the checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


DEFAULT_ROOT = Path(str(Path(__file__).resolve().parents[3]/'external/OT-Flow'))
CHECKPOINT_RELATIVE = Path('experiments/cnf/large/pretrained/pretrained_miniboone_checkpt.pth')
SOURCE_FILES = (
    'src/Phi.py',
    'src/OTFlowProblem.py',
    'evaluateLargeOTflow.py',
    'datasets/miniboone.py',
    'README.md',
)


def sha256(path):
    value = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def resolve_root(root=None):
    path = Path(root or os.environ.get('CDGAUGE_OTFLOW_ROOT', DEFAULT_ROOT)).resolve()
    if not (path / 'src' / 'Phi.py').is_file():
        raise FileNotFoundError(f'OT-Flow source root not found: {path}')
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
        'upstream': 'https://github.com/EmoryMLIP/OT-Flow',
        'paper': 'https://arxiv.org/abs/2006.00104',
    }


def _import_official(root):
    root = resolve_root(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import src.Phi as phi_module  # noqa: PLC0415 - resolved from the pinned checkout
    import src.OTFlowProblem as flow_module  # noqa: PLC0415
    return phi_module, flow_module


def load_checkpoint(path=None, root=None, device='cpu'):
    """Load the released checkpoint with official classes and report identity."""
    root = resolve_root(root)
    checkpoint = Path(path or root / CHECKPOINT_RELATIVE).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'OT-Flow checkpoint not found: {checkpoint}')
    import torch  # noqa: PLC0415

    phi_module, _ = _import_official(root)
    if sha256(checkpoint) != 'afb8e7cfc759f1d924e5c9df6a4e0515b16258889ac5b876c088937e66d81b60':
        raise ValueError('unrecognized OT-Flow artifact')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if not isinstance(payload, dict) or 'state_dict' not in payload or 'args' not in payload:
        raise ValueError('checkpoint does not contain the official state_dict/args payload')
    args = payload['args']
    state = payload['state_dict']
    d = int(state['A'].shape[1]) - 1
    net = phi_module.Phi(nTh=int(args.nTh), m=int(args.m), d=d, alph=list(args.alph))
    incompatible = net.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(f'state_dict mismatch: {incompatible}')
    net = net.to(device)
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    return net, {
        'checkpoint': str(checkpoint),
        'checkpoint_sha256': sha256(checkpoint),
        'checkpoint_bytes': checkpoint.stat().st_size,
        'source': source_manifest(root),
        'data_dimension': d,
        'auxiliary_dimensions': 3,
        'hidden_width': int(args.m),
        'resnet_layers': int(args.nTh),
        'alpha': [float(value) for value in args.alph],
        'trained_precision': str(state['A'].dtype).replace('torch.', ''),
        'official_data': str(getattr(args, 'data', 'miniboone')),
        'official_solver': 'rk4',
        'official_num_steps': 18,
        'training_args_summary': {key: str(getattr(args, key)) for key in ('m', 'nTh', 'alph')},
        'note': ('state_dict is the released training precision; the audit casts it losslessly to '
                 'float64 for Jacobians and records the cast explicitly'),
    }


def cast_network(net, dtype):
    import torch  # noqa: PLC0415

    target = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    return net.to(target)


def velocity(net, x, time, alph, create_graph=False):
    """Velocity of the position coordinates, matching official ``odefun``."""
    import torch  # noqa: PLC0415

    if x.ndim != 2:
        raise ValueError('x must be a batch of states')
    with torch.enable_grad():
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)
        stamp = torch.full((x.shape[0], 1), float(time), dtype=x.dtype, device=x.device)
        z = torch.cat([x, stamp], dim=1)
        potential = net(z)
        gradient = torch.autograd.grad(potential.sum(), z, create_graph=create_graph)[0][:, :x.shape[1]]
    return -gradient / float(alph[0])


def step_rk4(net, x, time, h, alph, create_graph=False):
    """One step of the released ``stepRK4`` including its third-stage reuse.

    Official code forms ``K = h*odefun(z0 + 0.5*K, ...)`` twice.  The second
    call therefore reuses the second stage rather than the first.  The released
    linear part is still the fourth-order Taylor polynomial ``P4(h B)``; this is
    recorded in ``structure_audit`` and checked numerically in the tests.
    """
    k1 = h * velocity(net, x, time, alph, create_graph=create_graph)
    state = x + k1 / 6.0
    k2 = h * velocity(net, x + 0.5 * k1, time + h / 2.0, alph, create_graph=create_graph)
    state = state + k2 / 3.0
    k3 = h * velocity(net, x + 0.5 * k2, time + h / 2.0, alph, create_graph=create_graph)
    state = state + k3 / 3.0
    k4 = h * velocity(net, x + k3, time + h, alph, create_graph=create_graph)
    return state + k4 / 6.0


def step_rk1(net, x, time, h, alph, create_graph=False):
    return x + h * velocity(net, x, time, alph, create_graph=create_graph)


def xmap(net, x, tspan, num_steps, alph, stepper='rk4', create_graph=False):
    h = (float(tspan[1]) - float(tspan[0])) / int(num_steps)
    state = x
    time = float(tspan[0])
    stepper_fn = step_rk4 if stepper == 'rk4' else step_rk1 if stepper == 'rk1' else None
    if stepper_fn is None:
        raise ValueError(f'unsupported stepper: {stepper}')
    for _ in range(int(num_steps)):
        state = stepper_fn(net, state, time, h, alph, create_graph=create_graph)
        time += h
    return state


def official_xmap(net, x, tspan, num_steps, alph, stepper='rk4', root=None):
    """Call the unmodified official ``integrate`` and keep the position block."""
    import torch  # noqa: PLC0415

    _, flow_module = _import_official(root)
    with torch.enable_grad():
        padded = flow_module.integrate(x, net, list(tspan), int(num_steps), stepper=stepper, alph=list(alph))
    return padded[:, :x.shape[1]]


def jacobian(net, state, tspan, num_steps, alph, stepper='rk4'):
    """Full d x d Jacobian of the released fixed-step map at one state.

    All d cotangents are pushed through the graph in one batched VJP
    (``is_grads_batched``).  On CPU this is markedly faster than a Python loop;
    on the audit GPU it removes the per-row dispatch overhead.  The result is
    cross-checked against central differences by the runner and the tests.
    """
    import torch  # noqa: PLC0415

    d = int(state.numel())
    flat = state.reshape(1, d).detach().requires_grad_(True)
    with torch.enable_grad():
        mapped = xmap(net, flat, tspan, num_steps, alph, stepper, create_graph=True).reshape(d)
        basis = torch.eye(d, dtype=state.dtype, device=state.device)
        matrix = torch.autograd.grad(mapped, flat, grad_outputs=basis, is_grads_batched=True)[0]
    return matrix.reshape(d, d).detach()


def determinant_stats(matrix):
    import torch  # noqa: PLC0415

    sign, logabs = torch.linalg.slogdet(matrix)
    singular = torch.linalg.svdvals(matrix)
    return {
        'sign': int(sign.item()),
        'logabsdet': float(logabs.item()),
        'det': float(torch.linalg.det(matrix).item()),
        'sigma_min': float(singular.min().item()),
        'sigma_max': float(singular.max().item()),
        'condition': float((singular.max() / singular.min()).item()),
    }


def determinant_sign_high_precision(matrix, dps=60):
    """Sign of the determinant of the *given float64 matrix* at high precision.

    This isolates LU rounding inside ``torch.linalg.det``; it does not turn a
    float Jacobian into an interval enclosure of the true map.
    """
    import mpmath as mp  # noqa: PLC0415

    with mp.workdps(int(dps)):
        values = [[mp.mpf(float(value)) for value in row] for row in matrix.detach().cpu().tolist()]
        determinant = mp.det(mp.matrix(values))
        return {'dps': int(dps), 'sign': int(mp.sign(determinant)),
                'log10_absdet': float(mp.log10(abs(determinant))) if determinant != 0 else None}


def _load_miniboone_module(root):
    """Import the official ``datasets/miniboone.py`` without the sibling loaders.

    ``datasets/__init__.py`` imports BSDS300, which needs h5py and is unrelated
    to MINIBOONE.  The shim supplies only the ``datasets.root`` constant that
    ``miniboone.py`` reads, and executes the official preprocessing verbatim.
    """
    import importlib.util
    import types

    module_path = Path(root) / 'datasets' / 'miniboone.py'
    if not module_path.is_file():
        raise FileNotFoundError(f'official MINIBOONE loader not found: {module_path}')
    package = types.ModuleType('datasets')
    package.root = str(Path(root) / 'data') + os.sep
    previous = sys.modules.get('datasets')
    sys.modules['datasets'] = package
    try:
        spec = importlib.util.spec_from_file_location('_otflow_miniboone', module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is not None:
            sys.modules['datasets'] = previous
        else:
            sys.modules.pop('datasets', None)
    return module


def load_reference_states(root=None, device='cpu', dtype='float64'):
    """Normalized MINIBOONE test features shipped with the official repository."""
    import torch  # noqa: PLC0415

    root = resolve_root(root)
    module = _load_miniboone_module(root)
    data = module.MINIBOONE()
    features = torch.as_tensor(np.asarray(data.tst.x), dtype=getattr(torch, dtype), device=device)
    return features, {
        'source': 'datasets.MINIBOONE().tst.x',
        'split': 'test',
        'shape': list(features.shape),
        'dtype': dtype,
        'coordinate_min': features.min(dim=0).values.cpu().tolist(),
        'coordinate_max': features.max(dim=0).values.cpu().tolist(),
        'note': 'official normalization is part of the audited coordinate system',
    }


def latent_states(count, dimension, seed, device='cpu', dtype='float64'):
    import torch  # noqa: PLC0415

    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    values = torch.randn(int(count), int(dimension), generator=generator, dtype=torch.float64)
    return values.to(device=device, dtype=getattr(torch, dtype))


def _spectral(matrix):
    import torch  # noqa: PLC0415

    return float(torch.linalg.matrix_norm(matrix, ord=2).item())


def structure_audit(net, metadata):
    """Exact-form facts about the official RK4 update, with float-evaluated bounds.

    The proof obligations are:
      * ``u(x, t)`` is bounded on t in [0, 1] (``N`` uses the antiderivative of
        tanh, so every derivative factor is bounded by 1);
      * one step has linear part ``P4(h B)`` with ``P4(z) > 0`` for all real z;
      * therefore a k-step map is ``P4(h B)^k x + bounded``, proper with degree
        +1, and a negative determinant at one point would force a collision.
    The numbers below are float evaluations of those bounds.  Their *finiteness*
    is what the argument needs; they are not interval certificates.
    """
    import torch  # noqa: PLC0415

    A = net.A.detach().to(torch.float64)
    d = int(metadata['data_dimension'])
    alpha0 = float(metadata['alpha'][0])
    q = A.t() @ A
    B = -q[:d, :d] / alpha0
    cross = -q[:d, d:] / alpha0
    linear = -net.c.weight.detach().to(torch.float64)[:, :d] / alpha0
    # Bound on ||grad_x (w' N(x,t))||: the ResNet backward recursion multiplies
    # by (1 + h ||W_i||) because |tanh| <= 1.
    layers = [layer.weight.detach().to(torch.float64) for layer in net.N.layers]
    h_resnet = 1.0 / (int(metadata['resnet_layers']) - 1)
    factor = 1.0
    for weight in layers[1:]:
        factor *= 1.0 + h_resnet * _spectral(weight)
    network_bound = _spectral(net.w.weight.detach().to(torch.float64)) * factor * _spectral(layers[0])
    displacement_bound = network_bound + _spectral(cross) + float(torch.linalg.vector_norm(linear).item())

    def p4(z):
        return 1.0 + z + z ** 2 / 2.0 + z ** 3 / 6.0 + z ** 4 / 24.0

    eigenvalues = torch.linalg.eigvalsh(B)
    rank = int(torch.linalg.matrix_rank(B, atol=1e-9 * max(1.0, _spectral(B))).item())
    return {
        'state_dimension': d,
        'velocity_form': 'v(x,t) = B x + u(x,t) with B = -A_x^T A_x / alpha0',
        'B_rank': rank,
        'B_rank_upper_bound': int(min(A.shape[0], d)),
        'B_spectrum_min': float(eigenvalues.min().item()),
        'B_spectrum_max': float(eigenvalues.max().item()),
        'B_smallest_abs_eigenvalue': float(eigenvalues.abs().min().item()),
        'B_invertible': bool(rank == d),
        'bounded_displacement_float64_upper_bound': displacement_bound,
        'bounded_displacement_components': {
            'network_gradient_term': network_bound,
            'time_cross_term': _spectral(cross),
            'linear_bias_term': float(torch.linalg.vector_norm(linear).item()),
        },
        'boundedness_note': ('u is bounded because |tanh| <= 1 makes every ResNet backward factor norm-bounded; '
                             'the reported number is a float evaluation, not an interval certificate'),
        'one_step_linear_polynomial': 'P4(z) = 1 + z + z^2/2 + z^3/6 + z^4/24',
        'P4_sos_identity': '24 P4(z) = (z^2 + 2z)^2 + 8 (z + 3/2)^2 + 6 > 0 for every real z',
        'P4_min_on_B_spectrum': float(p4(eigenvalues).min().item()),
        'P4_positive_on_spectrum': bool(float(p4(eigenvalues).min().item()) > 0.0),
        'linear_part_invertible_each_step': True,
        'degree_of_released_map': 1,
        'degree_argument': ('released RK4 step has linear part P4(hB); P4 > 0 on the real line and B is symmetric, '
                            'so P4(hB) has positive eigenvalues and the k-step linear part is invertible with '
                            'positive determinant; with a bounded remainder the map is proper of degree +1'),
        'official_step3_reuses_second_stage': True,
        'official_step3_note': ('src/OTFlowProblem.stepRK4 calls odefun(z0 + 0.5*K) twice; the second call uses the '
                                 'second stage. The released linear part is nevertheless P4(hB)'),
        'official_integrator_excludes_auxiliary_feedback': True,
        'auxiliary_note': ('log-determinant, transport cost and HJB residual are carried along but never enter the '
                           'position derivative'),
        'claim_boundary': ('the structural argument is exact for the released expressions; the audited numbers are '
                           'float64 evaluations and no interval certificate is claimed here'),
    }


def jacobian_finite_difference(net, state, tspan, num_steps, alph, stepper='rk4', step=1e-6):
    """Central differences of the released map in one batched evaluation."""
    import torch  # noqa: PLC0415

    d = int(state.numel())
    flat = state.reshape(d)
    directions = torch.eye(d, dtype=flat.dtype, device=flat.device) * float(step)
    batch = torch.cat([flat + directions, flat - directions], dim=0)
    with torch.no_grad():
        mapped = xmap(net, batch, tspan, num_steps, alph, stepper)
    plus, minus = mapped[:d], mapped[d:]
    return ((plus - minus) / (2.0 * float(step))).transpose(0, 1).detach()


def to_json(value):
    if isinstance(value, dict):
        return {str(key): to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def dumps(value):
    return json.dumps(to_json(value), indent=2, allow_nan=False, sort_keys=True)
