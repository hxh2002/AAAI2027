import numpy as np
import pytest
from scipy.optimize import root

from cdgauge_v5.core import Field, euler_map, factor_velocity
from cdgauge_v5.fullmap import (_lift_indices, align_terminal_lifts, canonical_collision,
                                canonical_lift_metrics, homotopy_in_h, main_residual,
                                propagate_full_collision, wrap)


def small_field():
    """Two main and two conditioning phases with a genuine factor collision."""
    return Field(np.zeros(2), np.array([[0.0, 0.2], [0.2, 0.0]]), np.zeros(2),
                 np.array([[0.0, 10.0], [10.0, 0.0]]),
                 np.array([[[0.3, -0.1], [0.1, 0.2]]]),
                 'standard', 1.0, 1.0, 1.0)


def factor_collision(field, h=0.1):
    witness = np.zeros(2)
    target = witness + h * factor_velocity(field, witness)
    solution = root(lambda x: x + h * factor_velocity(field, x) - target,
                    np.array([0.9, -0.9]), options={'maxfev': 400})
    assert solution.success
    assert np.linalg.norm(solution.fun, np.inf) < 1e-10
    return witness, solution.x


def test_main_residual_ignores_two_pi_lifts():
    field = small_field()
    h = 0.1
    theta, phi = np.array([0.4, -0.7]), np.array([0.2, 0.5])
    target = euler_map(field, np.r_[theta, phi], h, 0)[:field.n]
    assert np.linalg.norm(main_residual(field, theta, phi, 0, h, target), np.inf) < 1e-12
    lifted = theta + 2 * np.pi * np.array([1.0, -1.0])
    assert np.linalg.norm(main_residual(field, lifted, phi, 0, h, target), np.inf) < 1e-12
    # A genuine main mismatch is not hidden by wrapping.
    assert np.linalg.norm(wrap(target + 0.5) - wrap(target), np.inf) > 0.4


def test_h_homotopy_recovers_known_root():
    field = small_field()
    h = 0.1
    base = np.array([0.4, -0.7, 0.2, 0.5])
    target = euler_map(field, base, h, 0)[:field.n]
    result = homotopy_in_h(field, target, base[field.n:], 0, h, steps=21, max_iter=15)
    assert result['accepted'] is True
    assert result['failed_at_h'] is None
    assert result['residual_inf'] < 1e-10
    assert result['iterations'] > 0
    assert result['all_residuals']
    distance = np.linalg.norm(wrap(result['theta'] - base[:field.n]))
    assert distance < 1e-8


def test_wrong_conditioning_partner_is_not_reported_as_success():
    field = small_field()
    h = 0.1
    base = np.array([0.4, -0.7, 0.0, 0.0])
    phi_other = np.array([0.5, -0.3])
    target_factor = base[field.n:] + h * factor_velocity(field, base[field.n:])
    other_factor = phi_other + h * factor_velocity(field, phi_other)
    assert np.linalg.norm(np.angle(np.exp(1j * (other_factor - target_factor)))) > 0.1
    result = propagate_full_collision(field, base, phi_other, 0, h, starts=4)
    assert result['one_step_conditioning_gap'] > 0.1
    assert result['accepted'] is False
    assert result['full_map_numerical_collision'] is False
    assert result['full_map_collision'] is False
    assert result['interval_certified'] is False
    assert result['sampler_reachable'] is False


def test_ten_step_gap_matches_one_step_gap():
    field = small_field()
    h = 0.1
    witness, phi_other = factor_collision(field, h)
    base = np.r_[np.array([0.4, -0.7]), witness]
    result = propagate_full_collision(field, base, phi_other, 0, h, starts=4)
    assert result['accepted'] is True
    assert result['one_step_torus_gap'] < 1e-9
    assert result['ten_step_torus_gap'] < 1e-8
    assert abs(result['ten_step_torus_gap'] - result['one_step_torus_gap']) < 1e-7
    assert result['theta_torus_distance'] > 1e-8


def test_align_terminal_lifts_recovers_known_two_pi_offsets():
    za = np.array([0.1, -0.2, 0.3, 0.0])
    zb = za + 2 * np.pi * np.array([1.0, 0.0, -2.0, 3.0])
    result = align_terminal_lifts(za, zb)
    np.testing.assert_array_equal(result['m'], np.array([1, 0, -2, 3]))
    assert result['lift_components_nonzero'] == 3
    assert result['lift_max_abs'] == 3.0
    assert abs(result['terminal_raw_inf'] - 6 * np.pi) < 1e-12
    assert result['terminal_torus_inf'] < 1e-12
    # A small genuine mismatch survives wrapping and is not a lift.
    noisy = align_terminal_lifts(za, zb + np.array([0.0, 0.25, 0.0, 0.0]))
    np.testing.assert_array_equal(noisy['m'], np.array([1, 0, -2, 3]))
    assert noisy['terminal_torus_inf'] > 0.2


def test_lift_alignment_restores_canonical_terminal_on_periodic_map():
    field = small_field()
    h = 0.1
    base = np.array([0.4, -0.7, 0.2, 0.5])
    other = base + 2 * np.pi * np.array([1.0, -1.0, 2.0, 0.0])
    za, zb = base.copy(), other.copy()
    for _ in range(10):
        za = euler_map(field, za, h, 0)
        zb = euler_map(field, zb, h, 0)
    alignment = align_terminal_lifts(za, zb)
    np.testing.assert_array_equal(alignment['m'], np.array([1, -1, 2, 0]))
    assert alignment['terminal_raw_inf'] > 2 * np.pi
    assert alignment['terminal_torus_inf'] < 1e-10
    other_adjusted = other - 2 * np.pi * alignment['m']
    assert np.linalg.norm(wrap(other_adjusted - base), np.inf) < 1e-12
    zb2 = other_adjusted.copy()
    for _ in range(10):
        zb2 = euler_map(field, zb2, h, 0)
    restored = align_terminal_lifts(za, zb2)
    assert restored['lift_components_nonzero'] == 0
    assert restored['terminal_raw_inf'] < 1e-10


def test_align_terminal_lifts_rejects_invalid_components():
    with pytest.raises(ValueError):
        _lift_indices(np.array([0.5, 1.0]))
    with pytest.raises(ValueError):
        _lift_indices(np.array([np.nan]))
    with pytest.raises(ValueError):
        _lift_indices(np.array([np.inf]))
    with pytest.raises(ValueError):
        align_terminal_lifts(np.array([0.0, 0.0]), np.array([np.nan, 0.0]))
    with pytest.raises(ValueError):
        align_terminal_lifts(np.array([0.0, 0.0]), np.array([1e300, 0.0]))


def test_canonical_lift_metrics_requires_integer_mean():
    n = 4
    za = np.zeros(n)
    zero_mean = np.array([1, -1, 0, 0]) * 2 * np.pi
    accepted = canonical_lift_metrics(za, za + zero_mean, n)
    assert accepted['readout_equal_in_exact_arithmetic'] is True
    assert accepted['lift_sum'] == 0
    assert accepted['relative_wrapped_inf'] < 1e-12
    assert accepted['lift_integer_consistent'] is True

    nonzero_mean = np.array([1, 0, 0, 0]) * 2 * np.pi
    rejected = canonical_lift_metrics(za, za + nonzero_mean, n)
    assert rejected['readout_equal_in_exact_arithmetic'] is False
    assert rejected['lift_sum'] == 1
    assert rejected['relative_wrapped_inf'] > 1.0


def test_canonical_lift_metrics_rejects_malformed_inputs():
    with pytest.raises(ValueError):
        canonical_lift_metrics(np.zeros(4), np.zeros(3), 2)
    with pytest.raises(ValueError):
        canonical_lift_metrics(np.zeros(4), np.zeros(4), 0)
    with pytest.raises(ValueError):
        canonical_lift_metrics(np.zeros(4), np.zeros(4), 5)
    with pytest.raises(ValueError):
        canonical_lift_metrics(np.zeros(4), np.full(4, np.nan), 2)
    with pytest.raises(ValueError):
        canonical_lift_metrics(np.zeros(4), np.full(4, np.inf), 2)


def test_canonical_collision_reports_only_verified_fields():
    field = small_field()
    h = 0.1
    witness, phi_other = factor_collision(field, h)
    base = np.r_[np.array([0.4, -0.7]), witness]
    record = canonical_collision(field, base, phi_other, 0, h, steps=10, starts=4)
    assert record['full_map_collision'] is False
    assert record['interval_certified'] is False
    assert record['sampler_reachable'] is False
    assert record['steps'] == 10
    if record['accepted']:
        assert record['canonical_inputs_in_range'] is True
        assert record['readout_equal_in_exact_arithmetic'] is True
        assert record['lift_integer_consistent'] is True
        assert abs(record['lift_sum']) % field.n == 0
    else:
        assert record['reason']

