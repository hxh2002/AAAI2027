from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .core import array_hash, sha256


def state_errors(a, b, n_main):
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    result = {}
    for name, values in (('raw', delta), ('mod_2pi', np.arctan2(np.sin(delta), np.cos(delta)))):
        for block, part in (('', values), ('main_', values[:, :n_main]), ('cond_', values[:, n_main:])):
            result[f'{block}{name}_rms'] = float(np.sqrt(np.mean(part ** 2)))
            result[f'{block}{name}_max_abs'] = float(np.max(np.abs(part)))
    return result


def run_e4(model, field, initial_states, classes, artifact_dir, *,
           rtol=1e-9, atol=1e-11, strict_rtol=1e-11, strict_atol=1e-13,
           convergence_absolute_tolerance=1e-10, quality_features=None, quality_k=5, decode=False):
    """Compare paired terminal states; classes is one label per supplied input row.

    The caller supplies the checkpoint-loaded official model and matching Field.
    Strict tolerance verification covers every supplied sample (not a selected subset).
    Image quality is computed only from an explicitly supplied, hash-pinned feature
    bundle; nothing is downloaded or substituted.
    """
    import torch
    from torchdiffeq import odeint

    if model.solver != 'euler' or model.num_steps != 10 or model.integration_time != 1.0:
        raise ValueError('E4 requires official factory Euler/10 with T=1')
    if model.training:
        raise ValueError('E4 requires the official model in eval mode')
    param = next(model.parameters())
    if param.device.type != 'cpu':
        raise ValueError('E4 currently requires a CPU model; no implicit device conversion')
    for value in (rtol, atol, strict_rtol, strict_atol, convergence_absolute_tolerance):
        if not np.isfinite(value) or value <= 0:
            raise ValueError('tolerances must be finite and positive')
    if strict_rtol >= rtol or strict_atol >= atol:
        raise ValueError('strict tolerances must be smaller than reference tolerances')
    quality = None
    if quality_features is not None:
        from .metrics import feature_metrics, load_feature_bundle
        if not isinstance(quality_features, dict) or set(quality_features) != {'path', 'sha256'}:
            raise ValueError('quality metrics refused: quality_features must contain exactly path and sha256')
        if not quality_features['path'] or not quality_features['sha256']:
            raise ValueError('quality metrics refused: missing frozen feature path or hash')
        bundle, actual = load_feature_bundle(quality_features['path'], quality_features['sha256'])
        quality = feature_metrics(bundle['generated'], bundle['reference'], int(quality_k))
        quality.update({'status': 'computed_from_frozen_feature_bundle',
                        'bundle_path': str(Path(quality_features['path']).resolve()),
                        'bundle_sha256': actual,
                        'correspondence': 'features were supplied by the caller; they are not recomputed from '
                                          'the decoder output in this run'})

    states = np.asarray(initial_states, dtype=np.float64)
    labels = np.asarray(classes)
    if states.ndim != 2 or not len(states) or states.shape[1] != field.d or not np.isfinite(states).all():
        raise ValueError('initial_states must be a nonempty finite (samples, field.d) array')
    if (labels.shape != (len(states),) or not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels < 0) or np.any(labels >= field.classes)):
        raise ValueError('classes must contain one valid integer class per initial state')
    if model.dynamics.n != field.n or model.dynamics.state_dim != field.d:
        raise ValueError('official model and Field state dimensions differ')
    labels = labels.astype(np.int64)
    keys = ('factory_euler10', 'field_fp64_euler10', 'field_fp64_dopri5', 'field_fp64_dopri5_strict')
    arrays = {key: np.empty_like(states) for key in keys}
    arrays.update(initial=states.copy(), classes=labels)
    rows, images = [], {}
    p = {name: torch.as_tensor(getattr(field, name), dtype=torch.float64) for name in
         ('omega', 'K', 'omega_cond', 'K_cond', 'K_drive')}

    def rhs(x, c):
        th, ph = x[:, :field.n], x[:, field.n:]
        sm, cm, sc, cc = th.sin(), th.cos(), ph.sin(), ph.cos()
        return torch.cat((p['omega'] + cm * (sm @ p['K'].T) - sm * (cm @ p['K'].T)
            + cm * (sc @ p['K_drive'][c].T) - sm * (cc @ p['K_drive'][c].T),
            p['omega_cond'] + cc * (sc @ p['K_cond'].T) - sc * (cc @ p['K_cond'].T)), dim=1)

    with torch.no_grad():
        for c in np.unique(labels):
            idx = np.flatnonzero(labels == c)
            # Lift the exact same native-representable input into fp64 on all paths.
            native = torch.as_tensor(states[idx], dtype=param.dtype)
            z64 = native.double()
            arrays.setdefault('initial_native_lifted', np.empty_like(states))[idx] = z64.numpy()
            drive = model._class_drive(torch.full((len(idx),), int(c), dtype=torch.long))
            times = model._time_grid(native.device, param.dtype)
            factory = odeint(lambda t, x: model.dynamics(x, t, drive), native, times,
                             method=model.solver, options={'step_size': model.integration_time / model.num_steps})[-1]
            euler = z64.clone()
            counts = {'reference': 0, 'strict': 0}
            for _ in range(10):
                euler = euler + .1 * rhs(euler, int(c))
            def solve(name, rel, absolute):
                def fun(t, x):
                    counts[name] += 1
                    return rhs(x, int(c))
                return odeint(fun, z64, torch.tensor([0., 1.], dtype=torch.float64),
                              method='dopri5', rtol=rel, atol=absolute)[-1]
            dopri = solve('reference', rtol, atol)
            strict = solve('strict', strict_rtol, strict_atol)
            terminals = (factory, euler, dopri, strict)
            for key, value in zip(keys, terminals):
                if not torch.isfinite(value).all():
                    raise ArithmeticError(f'nonfinite E4 terminal: {key}, class {c}')
                arrays[key][idx] = value.double().numpy()
                if decode:
                    # Exactly the official forward readout/decoder route, unchanged dtype/weights.
                    image = model.decoder(model.readout(value.to(dtype=param.dtype)[:, :field.n])).numpy()
                    if not np.isfinite(image).all():
                        raise ArithmeticError('nonfinite official decoded output')
                    if key not in images:
                        images[key] = np.empty((len(states), *image.shape[1:]), dtype=image.dtype)
                    images[key][idx] = image
            err = state_errors(dopri.numpy(), strict.numpy(), field.n)
            diff = state_errors(euler.numpy(), dopri.numpy(), field.n)
            checks = {key: err[key] <= max(.01 * diff[key], convergence_absolute_tolerance) for key in err}
            rows.append({'class_id': int(c), 'samples': int(len(idx)), 'nfe': counts,
                         'factory_vs_fp64_euler10': state_errors(factory.numpy(), euler.numpy(), field.n),
                         'factory_vs_dopri5': state_errors(factory.numpy(), dopri.numpy(), field.n),
                         'fp64_euler10_vs_dopri5': diff, 'dopri5_tolerance_difference': err,
                         'convergence_checks': checks, 'converged': bool(all(checks.values()))})
    out = Path(artifact_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    artifact = out / 'e4_terminal_states.npz'
    np.savez_compressed(artifact, **arrays)
    image_comparisons = {}
    if images:
        for left, right in (('factory_euler10', 'field_fp64_euler10'),
                            ('factory_euler10', 'field_fp64_dopri5'),
                            ('field_fp64_euler10', 'field_fp64_dopri5')):
            delta = images[left].astype(np.float64) - images[right].astype(np.float64)
            mse = float(np.mean(delta ** 2))
            image_comparisons[f'{left}__vs__{right}'] = {
                'pixel_mse': mse,
                'pixel_psnr_db_peak_1': None if mse == 0 else float(10.0 * np.log10(1.0 / mse)),
                'pixel_max_abs': float(np.max(np.abs(delta))),
                'bitwise_equal': bool(np.array_equal(images[left], images[right])),
            }
    result = {'status': 'terminal_state_only', 'reference_status': 'numerically_converged' if all(r['converged'] for r in rows) else 'not_converged',
              'scope': 'numerical terminal comparison; not exact flow, hardware deployment, or image quality evidence',
              'input_semantics': 'same official-native representable input lifted to fp64; original input also saved',
              'input_sha256': array_hash(states), 'official_dtype': str(param.dtype),
              'strict_subset': 'all supplied samples; no difference-based selection',
              'tolerances': dict(rtol=rtol, atol=atol, strict_rtol=strict_rtol, strict_atol=strict_atol,
                                 convergence_absolute_tolerance=convergence_absolute_tolerance),
              'convergence_rule': 'every reported raw/mod-2pi block RMS/max <= max(1% Euler64-reference, absolute tolerance)',
              'quality_metrics': quality if quality is not None else {
                  'status': 'not_run',
                  'reason': 'no frozen feature bundle path and sha256 supplied; nothing downloaded or substituted'},
              'terminal_artifact': {'path': str(artifact), 'sha256': sha256(artifact)}, 'paired_results': rows,
              'image_comparisons': image_comparisons,
              'decoder': {'status': 'not_run' if not decode else 'official_readout_decoder',
                          'route': 'model.decoder(model.readout(terminal[:, :model.dynamics.n])); native dtype'}}
    if decode:
        path = out / 'e4_decoded_outputs.npz'
        np.savez_compressed(path, **images, classes=labels)
        result['decoder']['artifact'] = {'path': str(path), 'sha256': sha256(path)}
    json.dumps(result, allow_nan=False)
    (out / 'e4.json').write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))
    return result
