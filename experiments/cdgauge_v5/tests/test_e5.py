import numpy as np
import pytest
from scipy.optimize import root

from cdgauge_v5.certify import certify_root, factor_certificate
from cdgauge_v5.core import Field, factor_velocity


def collision_field():
    # h*K = 1 on the 2x2 conditioning factor: Phi(0, 0) = (0, 0) and the
    # second root of sin(2x) = x is a genuine distinct torus collision.
    K = np.array([[0.0, 10.0], [10.0, 0.0]])
    return Field(np.zeros(2), np.zeros((2, 2)), np.zeros(2), K,
                 np.zeros((1, 2, 2)), 'standard', 1.0, 1.0, 1.0)


def test_negative_factor_witness_and_distinct_root_certificate():
    field = collision_field()
    h = 0.1
    witness = np.zeros(2)
    cert = factor_certificate(field, witness, h)
    assert cert['status'] == 'certified'
    assert cert['sign'] == -1

    target = witness + h * factor_velocity(field, witness)
    start = np.array([0.9, -0.9])
    sol = root(lambda x: x + h * factor_velocity(field, x) - target, start,
               options={'maxfev': 200})
    assert sol.success
    assert np.linalg.norm(sol.fun, np.inf) < 1e-10
    assert np.linalg.norm(np.angle(np.exp(1j * (sol.x - witness)))) > 1e-3

    result = certify_root(field, witness, sol.x, h, radius=1e-6)
    assert result['status'] == 'certified_factor_exact_real_collision'
    assert result['root_existence_krawczyk_strict_inclusion'] is True
    assert result['torus_distinct_by_interval_sine'] is True
    assert result['full_map_collision'] is False
    assert result['sampler_reachable'] == 'not established'


def test_trivial_root_is_rejected_as_not_distinct():
    field = collision_field()
    result = certify_root(field, np.zeros(2), np.zeros(2), 0.1, radius=1e-6)
    assert result['root_existence_krawczyk_strict_inclusion'] is True
    assert result['torus_distinct_by_interval_sine'] is False
    assert result['status'] == 'unresolved'
