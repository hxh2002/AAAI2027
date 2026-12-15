"""Direct full-map collision propagation for E5.

The existing E5 homotopy moves the conditioning coordinate from the witness to
its certified factor-collision partner and solves the main fiber at every
intermediate point.  That requires the main block to stay invertible along the
path; a fold of an intermediate fiber makes the continuation fail even though
the target fiber at the collision partner may have a perfectly regular root.

This module instead solves the main fiber directly at the target conditioning
state.  It is a numerical construction only: the returned root is not an
interval certificate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import euler_map, extract_checkpoint, factor_velocity, jacobian


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def main_residual_raw(field, theta, phi, c, h, target):
    values = euler_map(field, np.r_[theta, phi], h, c)
    return values[:field.n] - target


def main_residual(field, theta, phi, c, h, target):
    """Residual on the torus: a 2*pi offset is the same point, not an error."""
    delta = main_residual_raw(field, theta, phi, c, h, target)
    return np.arctan2(np.sin(delta), np.cos(delta))


def main_jacobian(field, theta, phi, c, h):
    return np.eye(field.n) + h * jacobian(field, np.r_[theta, phi], c)[:field.n, :field.n]


def newton_main(field, target, phi, c, h, theta0, *, max_iter=40, tol=1e-11,
                max_step=1.0, line_search=16):
    """Damped Newton on the main fiber at a fixed conditioning state."""
    theta = wrap(np.asarray(theta0, dtype=np.float64))
    best = {'theta': theta.copy(), 'residual_inf': np.inf, 'iterations': 0,
            'accepted': False, 'condition': None}
    for iteration in range(1, max_iter + 1):
        residual = main_residual(field, theta, phi, c, h, target)
        residual_inf = float(np.linalg.norm(residual, np.inf))
        if residual_inf < best['residual_inf']:
            best.update(theta=theta.copy(), residual_inf=residual_inf,
                        iterations=iteration)
        if residual_inf < tol:
            best.update(accepted=True, residual_inf=residual_inf,
                        iterations=iteration)
            break
        matrix = main_jacobian(field, theta, phi, c, h)
        try:
            step = np.linalg.solve(matrix, residual)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(step).all():
            break
        step_norm = float(np.linalg.norm(step))
        if step_norm > max_step:
            step = step * (max_step / step_norm)
        accepted = False
        scale = 1.0
        for _ in range(line_search):
            candidate = wrap(theta - scale * step)
            value = float(np.linalg.norm(
                main_residual(field, candidate, phi, c, h, target), np.inf))
            if value < residual_inf:
                theta = candidate
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
    try:
        best['condition'] = float(np.linalg.cond(main_jacobian(field, best['theta'], phi, c, h)))
    except np.linalg.LinAlgError:
        best['condition'] = None
    return best


def homotopy_in_h(field, target, phi, c, h, *, steps=51, max_iter=15, tol=1e-12,
                  max_step=0.5):
    """Continue the main-fiber root along the step size, with fixed target.

    At ``h = 0`` the Euler map is the identity, so ``theta = target`` is an
    exact root.  The step size is then increased on a fixed grid up to ``h``;
    at every node a damped Newton iteration is run on the wrapped torus
    residual.  This bypasses folds of the conditioning homotopy because the
    target conditioning state stays fixed and only the main block moves.
    """
    target = np.asarray(target, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    if target.shape != (field.n,) or phi.shape != (field.m,):
        raise ValueError('homotopy_in_h received an invalid target or conditioning state')
    nodes = np.linspace(0.0, float(h), max(int(steps), 2))
    theta = wrap(target.copy())
    iterations = 0
    residual_inf = float(np.linalg.norm(
        main_residual(field, theta, phi, c, nodes[0], target), np.inf))
    failed_at_h = None
    all_residuals = []
    for node in nodes:
        node = float(node)
        for _ in range(int(max_iter)):
            residual = main_residual(field, theta, phi, c, node, target)
            residual_inf = float(np.linalg.norm(residual, np.inf))
            iterations += 1
            if residual_inf < tol:
                break
            matrix = main_jacobian(field, theta, phi, c, node)
            try:
                step = np.linalg.solve(matrix, residual)
            except np.linalg.LinAlgError:
                failed_at_h = node
                break
            if not np.isfinite(step).all():
                failed_at_h = node
                break
            step_norm = float(np.linalg.norm(step))
            if step_norm > max_step:
                step = step * (max_step / step_norm)
            accepted = False
            scale = 1.0
            for _ in range(16):
                candidate = wrap(theta - scale * step)
                value = float(np.linalg.norm(
                    main_residual(field, candidate, phi, c, node, target), np.inf))
                if value < residual_inf:
                    theta = candidate
                    residual_inf = value
                    accepted = True
                    break
                scale *= 0.5
            if not accepted:
                failed_at_h = node
                break
        all_residuals.append(float(residual_inf))
        if failed_at_h is not None:
            break
        if residual_inf >= tol:
            failed_at_h = node
            break
    accepted = failed_at_h is None and residual_inf < tol
    try:
        condition = float(np.linalg.cond(main_jacobian(field, theta, phi, c, h)))
        if not np.isfinite(condition):
            condition = None
    except np.linalg.LinAlgError:
        condition = None
    return {'theta': theta, 'residual_inf': float(residual_inf),
            'condition': condition, 'iterations': int(iterations),
            'accepted': bool(accepted), 'failed_at_h': failed_at_h,
            'all_residuals': all_residuals}


def _torus_gap(left, right):
    """Wrapped infinity gap of two full states; 2*pi lifts are not errors."""
    return float(np.linalg.norm(wrap(np.asarray(left) - np.asarray(right)), np.inf))


def _lift_indices(values):
    """Validate per-coordinate lift components as finite, integral indices."""
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('lift components must be finite')
    if not np.array_equal(values, np.trunc(values)):
        raise ValueError('lift components must be integers')
    if values.size and float(np.max(np.abs(values))) > 2.0 ** 53:
        raise ValueError('lift components exceed the exactly representable integer range')
    return values.astype(np.int64)


def align_terminal_lifts(za, zb, period=2.0 * np.pi):
    """Recover the per-coordinate 2*pi lift separating two terminal states.

    ``m = round((zb - za) / period)``.  The raw gap keeps the lift, the torus
    gap wraps it away; both are reported so a decoder result computed on the
    torus representative is never confused with the raw readout input.
    """
    za = np.asarray(za, dtype=np.float64)
    zb = np.asarray(zb, dtype=np.float64)
    if za.shape != zb.shape:
        raise ValueError('align_terminal_lifts requires matching state shapes')
    if not (np.isfinite(za).all() and np.isfinite(zb).all()):
        raise ValueError('align_terminal_lifts requires finite states')
    period = float(period)
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError('align_terminal_lifts requires a finite positive period')
    m = _lift_indices(np.rint((zb - za) / period))
    delta = zb - za
    return {'m': m,
            'terminal_raw_inf': float(np.linalg.norm(delta, np.inf)),
            'terminal_torus_inf': float(np.linalg.norm(wrap(delta), np.inf)),
            'lift_components_nonzero': int(np.count_nonzero(m)),
            'lift_max_abs': float(np.max(np.abs(m))) if m.size else 0.0}


def _decode_phases(model, state, field):
    import torch
    parameter = next(model.parameters())
    phases = torch.as_tensor(np.asarray(state, dtype=np.float64)[None, :field.n],
                             dtype=parameter.dtype)
    with torch.no_grad():
        image = model.decoder(model.readout(phases)).double().numpy()
    return np.asarray(image)


def readout_metrics(model, za, zb, zb2, field, *, adjusted_input=None,
                    period=2.0 * np.pi):
    """Compare the canonical and lift-adjusted readouts of two branches.

    ``za``/``zb`` are the canonical terminal states and ``zb2`` is the terminal
    state reached after re-running the lift-adjusted branch.  The official
    readout (``sin_cos`` + ``mean_relative``) is *not* invariant to per
    coordinate 2*pi shifts, so phases are passed to ``model.decoder`` exactly
    as given; no wrapping happens here.
    """
    za = np.asarray(za, dtype=np.float64)
    zb = np.asarray(zb, dtype=np.float64)
    zb2 = np.asarray(zb2, dtype=np.float64)
    for name, state in (('za', za), ('zb', zb), ('zb2', zb2)):
        if state.shape != (field.d,):
            raise ValueError(f'readout_metrics received an invalid {name}')
        if not np.isfinite(state).all():
            raise ValueError(f'readout_metrics received a non-finite {name}')
    alignment = align_terminal_lifts(za, zb, period=period)
    if adjusted_input is None:
        adjusted = zb - period * alignment['m']
    else:
        adjusted = np.asarray(adjusted_input, dtype=np.float64)
    if adjusted.shape != (field.d,) or not np.isfinite(adjusted).all():
        raise ValueError('readout_metrics received an invalid adjusted input')

    left = _decode_phases(model, za, field)
    canonical = _decode_phases(model, zb, field)
    adjusted_terminal = _decode_phases(model, zb2, field)
    canonical_delta = left - canonical
    adjusted_delta = left - adjusted_terminal
    readout = model.readout
    return {
        'canonical_decoded_pixel_mse': float(np.mean(canonical_delta ** 2)),
        'canonical_decoded_max_abs': float(np.max(np.abs(canonical_delta))),
        'canonical_decoded_bitwise_equal': bool(np.array_equal(left, canonical)),
        'lift_adjusted_decoded_pixel_mse': float(np.mean(adjusted_delta ** 2)),
        'lift_adjusted_decoded_max_abs': float(np.max(np.abs(adjusted_delta))),
        'lift_adjusted_decoded_bitwise_equal': bool(np.array_equal(left, adjusted_terminal)),
        'canonical_terminal_raw_inf': alignment['terminal_raw_inf'],
        'canonical_terminal_torus_inf': alignment['terminal_torus_inf'],
        'lift_components_nonzero': alignment['lift_components_nonzero'],
        'lift_max_abs': alignment['lift_max_abs'],
        'lift_adjusted_input_in_canonical_range': bool(np.all(np.abs(adjusted) <= np.pi)),
        'lift_adjusted_input_min': float(np.min(adjusted)),
        'lift_adjusted_input_max': float(np.max(adjusted)),
        'readout_encoding': str(getattr(readout, 'encoding', 'unknown')),
        'readout_relativization': str(getattr(readout, 'relativization', 'unknown')),
    }


def propagate_full_collision(field, base, phi_other, c, h, *, starts=4, seed=0,
                             decoder=None, steps=51, max_iter=15, tol=1e-12,
                             max_step=0.5):
    """Numerical full-map collision propagation for one witness and class.

    First a direct damped Newton with a few deterministic starts at the target
    conditioning state is tried.  If that fails, the main root is continued in
    the step size from the identity branch at ``h = 0`` to the requested ``h``.
    The result is numerical only: no interval certificate is produced.
    """
    base = np.asarray(base, dtype=np.float64)
    phi_other = np.asarray(phi_other, dtype=np.float64)
    if base.shape != (field.d,) or phi_other.shape != (field.m,):
        raise ValueError('propagate_full_collision received invalid states')
    theta_witness = base[:field.n].copy()
    phi_witness = base[field.n:].copy()

    image = euler_map(field, base, h, c)
    target = image[:field.n]

    direct = solve_main_fiber(field, target, phi_other, c, h, starts=starts, seed=seed)
    direct_accepted = bool(direct['accepted'])
    if direct_accepted:
        theta = direct['theta']
        residual_inf = float(direct['residual_inf'])
        condition = direct['condition']
        iterations = int(direct['iterations'])
        failed_at_h = None
        method = 'direct_newton'
        homotopy = None
    else:
        homotopy = homotopy_in_h(field, target, phi_other, c, h, steps=steps,
                                 max_iter=max_iter, tol=tol, max_step=max_step)
        theta = homotopy['theta']
        residual_inf = float(homotopy['residual_inf'])
        condition = homotopy['condition']
        iterations = int(homotopy['iterations'])
        failed_at_h = homotopy['failed_at_h']
        method = 'h_homotopy' if homotopy['accepted'] else 'h_homotopy_failed'

    other = np.r_[theta, phi_other]
    main_accepted = bool(direct_accepted or (homotopy is not None and homotopy['accepted']))

    states = {}
    for count in (1, 10):
        za, zb = base.copy(), other.copy()
        for _ in range(count):
            za = euler_map(field, za, h, c)
            zb = euler_map(field, zb, h, c)
        states[count] = (za, zb)

    one_step_gap = _torus_gap(states[1][0], states[1][1])
    ten_step_gap = _torus_gap(states[10][0], states[10][1])
    one_main_gap = _torus_gap(states[1][0][:field.n], states[1][1][:field.n])
    one_conditioning_gap = _torus_gap(states[1][0][field.n:], states[1][1][field.n:])
    ten_main_gap = _torus_gap(states[10][0][:field.n], states[10][1][:field.n])
    ten_conditioning_gap = _torus_gap(states[10][0][field.n:], states[10][1][field.n:])

    accepted = bool(main_accepted and residual_inf < 1e-10 and one_step_gap < 1e-9)
    theta_delta = wrap(theta - theta_witness)
    residual_value = float(residual_inf) if np.isfinite(residual_inf) else None
    result = {
        'class': int(c), 'class_id': int(c), 'h': float(h), 'method': method,
        'accepted': accepted, 'main_accepted': main_accepted,
        'failed_at_h': failed_at_h,
        'residual': residual_value, 'residual_inf': residual_value,
        'condition': condition, 'iterations': int(iterations),
        'direct_accepted': direct_accepted,
        'direct_residual_inf': float(direct['residual_inf']),
        'direct_starts_attempted': int(direct['starts_attempted']),
        'homotopy_accepted': bool(homotopy['accepted']) if homotopy is not None else None,
        'homotopy_all_residuals': homotopy['all_residuals'] if homotopy is not None else None,
        'theta_prime': theta.tolist(),
        'phi_other': phi_other.tolist(),
        'theta_torus_distance': float(np.linalg.norm(theta_delta)),
        'theta_euclidean_distance': float(np.linalg.norm(theta - theta_witness)),
        'conditioning_distance': float(np.linalg.norm(phi_other - phi_witness)),
        'conditioning_torus_distance': _torus_gap(phi_witness, phi_other),
        'one_step_torus_gap': one_step_gap,
        'ten_step_torus_gap': ten_step_gap,
        'one_step_main_gap': one_main_gap,
        'one_step_conditioning_gap': one_conditioning_gap,
        'ten_step_main_gap': ten_main_gap,
        'ten_step_conditioning_gap': ten_conditioning_gap,
        'base_state_sha256': hashlib.sha256(
            np.ascontiguousarray(base).tobytes()).hexdigest(),
        'other_state_sha256': hashlib.sha256(
            np.ascontiguousarray(other).tobytes()).hexdigest(),
        'state_sha256': hashlib.sha256(
            np.ascontiguousarray(other).tobytes()).hexdigest(),
        'theta_prime_sha256': hashlib.sha256(
            np.ascontiguousarray(theta).tobytes()).hexdigest(),
        'full_map_numerical_collision': accepted,
        'full_map_collision': False,
        'interval_certified': False,
        'sampler_reachable': False,
        'scope': 'numerical full-map collision in the fp64 field Euler map with fixed '
                 'conditioning partner; not interval-certified, not sampler-reachable, '
                 'not the release fp32 program',
    }
    if decoder is not None and accepted:
        # This is a torus-representative result: both branches are wrapped to
        # the same canonical representative before decoding.  It is therefore
        # *not* the raw 10-step readout and says nothing about lift alignment.
        # Prefer readout_metrics() for the official readout comparison.
        left = decoder(wrap(states[1][0]))
        right = decoder(wrap(states[1][1]))
        result['torus_representative_decoded_pixel_mse'] = float(np.mean((left - right) ** 2))
        result['torus_representative_decoded_bitwise_equal'] = bool(np.array_equal(left, right))
        result['torus_representative_decoded_shape'] = list(np.asarray(left).shape)
        # Deprecated aliases kept for older result readers.
        result['decoded_pixel_mse'] = result['torus_representative_decoded_pixel_mse']
        result['decoded_bitwise_equal'] = result['torus_representative_decoded_bitwise_equal']
        result['decoded_shape'] = result['torus_representative_decoded_shape']
    else:
        result['torus_representative_decoded_pixel_mse'] = None
        result['torus_representative_decoded_bitwise_equal'] = None
        result['torus_representative_decoded_shape'] = None
        result['decoded_pixel_mse'] = None
        result['decoded_bitwise_equal'] = None
        result['decoded_shape'] = None
    return result


def solve_main_fiber(field, target, phi, c, h, *, starts=8, seed=0):
    """Try a deterministic set of starts; return the best numerical root."""
    rng = np.random.default_rng(int(seed))
    guesses = [wrap(target)]
    current = wrap(target)
    for _ in range(4):
        current = wrap(target - h * field.velocity(np.r_[current, phi], c)[:field.n])
        guesses.append(current.copy())
    for scale in (1e-3, 1e-2, 1e-1, 0.5, 1.0):
        guesses.append(wrap(target + rng.normal(0.0, scale, field.n)))
    attempts = []
    for index, guess in enumerate(guesses[:max(int(starts), 1)]):
        attempt = newton_main(field, target, phi, c, h, guess)
        attempt['start_id'] = index
        attempts.append(attempt)
        if attempt['accepted']:
            break
    attempts.sort(key=lambda row: row['residual_inf'])
    best = attempts[0]
    best['starts_attempted'] = len(attempts)
    best['all_residuals'] = [float(row['residual_inf']) for row in attempts]
    return best


def collision_probe(field, base, phi_other, c, h, *, starts=8, seed=0):
    """Solve the full-map collision for one witness and report the numerical gap."""
    base = np.asarray(base, dtype=np.float64)
    target = euler_map(field, base, h, c)[:field.n]
    solved = solve_main_fiber(field, target, phi_other, c, h, starts=starts, seed=seed)
    theta_prime = solved['theta']
    other = np.r_[theta_prime, phi_other]
    left = euler_map(field, base, h, c)
    right = euler_map(field, other, h, c)
    one_step_gap = float(np.linalg.norm(left - right, np.inf))
    one_step_torus = float(np.linalg.norm(np.angle(np.exp(1j * (left - right))), np.inf))
    theta_delta = np.angle(np.exp(1j * (theta_prime - base[:field.n])))
    return {
        'status': 'numerical_full_map_collision' if solved['residual_inf'] < 1e-10 else 'unresolved',
        'main_residual_inf': float(solved['residual_inf']),
        'iterations': int(solved['iterations']),
        'starts_attempted': int(solved['starts_attempted']),
        'all_residuals': solved['all_residuals'],
        'main_condition': solved['condition'],
        'theta_prime': theta_prime.tolist(),
        'phi_other': np.asarray(phi_other, dtype=np.float64).tolist(),
        'theta_torus_distance': float(np.linalg.norm(theta_delta)),
        'theta_euclidean_distance': float(np.linalg.norm(theta_prime - base[:field.n])),
        'conditioning_distance': float(np.linalg.norm(phi_other - base[field.n:])),
        'one_step_gap_inf': one_step_gap,
        'one_step_torus_gap_inf': one_step_torus,
        'full_map_collision': bool(solved['residual_inf'] < 1e-10 and one_step_gap < 1e-9),
    }


def canonical_lift_metrics(za, zb, n, period=2.0 * np.pi):
    """Readout-equivalence metrics for two terminal main-phase blocks.

    The official readout is ``sin_cos`` after ``mean_relative`` relativization.
    If ``z_b - z_a = period * m`` for an integer vector ``m``, then the
    relative phases differ by ``period * (m - mean(m))``.  ``sin_cos`` is
    invariant to that difference exactly when ``sum(m)`` is a multiple of the
    main block dimension, i.e. when the lift has an integer mean.
    """
    za = np.asarray(za, dtype=np.float64)
    zb = np.asarray(zb, dtype=np.float64)
    if za.shape != zb.shape or za.ndim != 1:
        raise ValueError('canonical_lift_metrics requires two matching vectors')
    n = int(n)
    if not 0 < n <= za.size:
        raise ValueError('canonical_lift_metrics requires a valid main dimension')
    if not (np.isfinite(za).all() and np.isfinite(zb).all()):
        raise ValueError('canonical_lift_metrics requires finite states')
    period = float(period)
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError('canonical_lift_metrics requires a finite positive period')
    delta = zb[:n] - za[:n]
    ratio = delta / period
    m = _lift_indices(np.rint(ratio))
    fit = float(np.max(np.abs(ratio - m))) if m.size else 0.0
    relative = delta - delta.mean()
    wrapped = wrap(relative)
    lift_sum = int(m.sum())
    return {
        'terminal_main_raw_inf': float(np.linalg.norm(delta, np.inf)),
        'lift_components_nonzero': int(np.count_nonzero(m)),
        'lift_max_abs': float(np.max(np.abs(m))) if m.size else 0.0,
        'lift_sum': lift_sum,
        'lift_sum_mod_n': int(lift_sum % n),
        'lift_fit_max_abs': fit,
        'lift_integer_consistent': bool(fit < 1e-6),
        'relative_raw_inf': float(np.linalg.norm(relative, np.inf)),
        'relative_wrapped_inf': float(np.linalg.norm(wrapped, np.inf)),
        'readout_equal_in_exact_arithmetic': bool(lift_sum % n == 0),
    }


def canonical_collision(field, base, phi_other, c, h, *, steps=10, starts=4,
                        seed=0, decoder=None):
    """Build a canonical-range full-map collision and measure readout equality.

    The torus collision from :func:`propagate_full_collision` is first lifted to
    a canonical representative in ``[-pi, pi]``.  The ten-step terminal main
    blocks are then compared with :func:`canonical_lift_metrics`; a collision is
    accepted only when both inputs are canonical and the terminal lift has an
    integer mean, which is exactly the condition for the official
    ``mean_relative`` + ``sin_cos`` readout to agree in exact arithmetic.
    """
    base = np.asarray(base, dtype=np.float64)
    phi_other = np.asarray(phi_other, dtype=np.float64)
    if base.shape != (field.d,) or phi_other.shape != (field.m,):
        raise ValueError('canonical_collision received invalid states')
    steps = int(steps)
    if steps < 1:
        raise ValueError('canonical_collision requires at least one step')
    propagation = propagate_full_collision(
        field, base, phi_other, c, h, starts=starts, seed=seed, decoder=decoder)
    record = {
        'class_id': int(c), 'h': float(h), 'steps': steps,
        'propagation_accepted': bool(propagation['accepted']),
        'propagation_residual_inf': propagation['residual_inf'],
        'propagation_method': propagation['method'],
        'theta_torus_distance': propagation['theta_torus_distance'],
        'theta_euclidean_distance': propagation['theta_euclidean_distance'],
        'conditioning_distance': propagation['conditioning_distance'],
        'conditioning_torus_distance': propagation['conditioning_torus_distance'],
        'base_state_sha256': propagation['base_state_sha256'],
        'other_state_sha256': propagation['other_state_sha256'],
        'theta_prime_sha256': propagation['theta_prime_sha256'],
    }
    if not propagation['accepted']:
        record.update({'accepted': False,
                       'reason': 'full-map torus homotopy did not converge'})
        return record

    xa = wrap(base.copy())
    xb = np.r_[wrap(np.asarray(propagation['theta_prime'], dtype=np.float64)),
               wrap(phi_other.copy())]
    record.update({
        'canonical_state_a': xa.tolist(),
        'canonical_state_b': xb.tolist(),
        'canonical_input_min': float(min(xa.min(), xb.min())),
        'canonical_input_max': float(max(xa.max(), xb.max())),
        'canonical_inputs_in_range': bool(
            xa.min() >= -np.pi and xa.max() <= np.pi
            and xb.min() >= -np.pi and xb.max() <= np.pi),
        'initial_torus_distance': _torus_gap(xa, xb),
        'initial_main_torus_distance': _torus_gap(xa[:field.n], xb[:field.n]),
        'initial_conditioning_torus_distance': _torus_gap(xa[field.n:], xb[field.n:]),
        'canonical_state_a_sha256': hashlib.sha256(
            np.ascontiguousarray(xa).tobytes()).hexdigest(),
        'canonical_state_b_sha256': hashlib.sha256(
            np.ascontiguousarray(xb).tobytes()).hexdigest(),
    })

    za, zb = xa.copy(), xb.copy()
    for _ in range(steps):
        za = euler_map(field, za, h, c)
        zb = euler_map(field, zb, h, c)
    record.update(canonical_lift_metrics(za, zb, field.n))
    record['terminal_state_a_sha256'] = hashlib.sha256(
        np.ascontiguousarray(za).tobytes()).hexdigest()
    record['terminal_state_b_sha256'] = hashlib.sha256(
        np.ascontiguousarray(zb).tobytes()).hexdigest()

    if decoder is not None:
        left = np.asarray(decoder(za))
        right = np.asarray(decoder(zb))
        delta = left - right
        record.update({
            'decoded_pixel_mse': float(np.mean(delta ** 2)),
            'decoded_max_abs': float(np.max(np.abs(delta))),
            'decoded_bitwise_equal': bool(np.array_equal(left, right)),
            'decoded_shape': list(left.shape),
        })
    else:
        record.update({'decoded_pixel_mse': None, 'decoded_max_abs': None,
                       'decoded_bitwise_equal': None, 'decoded_shape': None})

    record['accepted'] = bool(
        record['canonical_inputs_in_range']
        and record['lift_integer_consistent']
        and record['readout_equal_in_exact_arithmetic'])
    record['full_map_collision'] = False
    record['interval_certified'] = False
    record['sampler_reachable'] = False
    record['scope'] = ('fp64 field Euler ten-step canonical-range collision; '
                       'readout equality follows from an integer-mean terminal lift; '
                       'not interval-certified and not sampler-reachable')
    return record


def release_fp32_readout(model, xa, xb, class_id, n):
    """Run the official factory solver in float32 and compare decoded images.

    This mirrors ``Un0.forward`` (same model, solver, step count, time grid and
    class drive) but starts from two supplied states instead of sampling.
    """
    import torch
    from torchdiffeq import odeint

    model.eval()
    param = next(model.parameters())
    device, dtype = param.device, param.dtype
    x = torch.as_tensor(np.stack([np.asarray(xa), np.asarray(xb)]),
                        dtype=dtype, device=device)
    labels = torch.tensor([int(class_id), int(class_id)], dtype=torch.long,
                          device=device)
    drive = model._class_drive(labels)
    times = model._time_grid(device=device, dtype=dtype)
    with torch.no_grad():
        states = odeint(lambda t, state: model.dynamics(state, t, drive), x, times,
                        method=model.solver,
                        options={'step_size': model.integration_time / model.num_steps})
        final = states[-1]
        image = model.decoder(model.readout(final[:, :n]))
    delta = image[0] - image[1]
    terminal = final[0] - final[1]
    uint8 = ((image.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0 + 0.5).clamp(0.0, 255.0).to(torch.uint8)
    uint8_delta = uint8[0].to(torch.int16) - uint8[1].to(torch.int16)
    return {
        'solver': str(model.solver), 'num_steps': int(model.num_steps),
        'integration_time': float(model.integration_time),
        'dtype': str(dtype), 'device': str(device),
        'float_bitwise_equal': bool(torch.equal(image[0], image[1])),
        'float_max_abs': float(delta.abs().max()),
        'float_pixel_mse': float((delta ** 2).mean()),
        'uint8_bitwise_equal': bool(torch.equal(uint8[0], uint8[1])),
        'uint8_max_abs': int(uint8_delta.abs().max()),
        'uint8_differing_pixels': int((uint8[0] != uint8[1]).sum()),
        'uint8_total_pixels': int(uint8[0].numel()),
        'terminal_max_abs': float(terminal.abs().max()),
        'terminal_main_max_abs': float((final[0, :n] - final[1, :n]).abs().max()),
        'terminal_conditioning_max_abs': float((final[0, n:] - final[1, n:]).abs().max()),
    }


def _load_smoke_states(field, seed=20261024, samples=2, classes=10):
    rng = np.random.default_rng(int(seed))
    return {c: rng.uniform(-np.pi, np.pi, (int(samples), field.d)) for c in range(int(classes))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint')
    parser.add_argument('e5_result')
    parser.add_argument('--class-id', type=int, default=7)
    parser.add_argument('--witness-index', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20261024)
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--h', type=float, default=0.1)
    parser.add_argument('--starts', type=int, default=8)
    args = parser.parse_args()
    result = json.loads(Path(args.e5_result).read_text())
    certified = [row for row in result['collision_search']['results']
                 if row.get('certified') and int(row['class_id']) == args.class_id]
    if not certified:
        raise SystemExit('no certified factor collision for the requested class')
    phi_other = np.asarray(certified[0]['candidate'], dtype=np.float64)
    field, _ = extract_checkpoint(args.checkpoint)
    states = _load_smoke_states(field, seed=args.seed, samples=args.samples)
    base = states[args.class_id][args.witness_index]
    witness = base[field.n:]
    factor_gap = float(np.linalg.norm(
        phi_other + args.h * factor_velocity(field, phi_other)
        - (witness + args.h * factor_velocity(field, witness)), np.inf))
    probe = collision_probe(field, base, phi_other, args.class_id, args.h,
                            starts=args.starts, seed=args.seed)
    probe['factor_gap_inf'] = factor_gap
    print(json.dumps(probe, indent=2))


if __name__ == '__main__':
    main()
