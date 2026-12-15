"""Focused checks for the circle theorem and the added step-count ranges."""
import json
from fractions import Fraction as F
from math import pi
import pytest
from core import HERE, load, T
from right_inverse import polygon_error, euler_error
import threshold


def test_extreme_and_cut():
    assert polygon_error([0, 0, 1]) == 0
    assert polygon_error([0, 1, 0, 1]) == F(1, 2)
    assert polygon_error([0, F(-1, 4), F(5, 4), 1]) == F(1, 4)
    assert polygon_error([0, 10, -9, 1]) == F(1, 2)
    assert polygon_error([7, 8, 7, 8]) == F(1, 2)
    with pytest.raises(ValueError):
        polygon_error([0, 2])


def test_error_curve():
    assert euler_error(0) == euler_error(1) == 0
    assert .353 < euler_error(1.6) < .354
    assert abs(euler_error(2) - (3**.5 - pi/3)) < 1e-12


def test_factor_independent():
    import numpy as np
    saved = json.loads((HERE/"results/threshold.json").read_text())
    rows = threshold.small()
    assert len(rows) == 19 and rows == saved["factor"]
    C = np.array(load("1024")[1], dtype=float) / float(T)
    for row in rows:
        w = np.array(list(map(int, row["quarter_turns"])))
        A = C * np.array([1, 0, -1, 0])[(w[:, None] - w) % 4]
        H = np.eye(8) + (A - np.diag(A.sum(1))) / row["N"]
        assert np.linalg.slogdet(H)[0] == -1


def test_middle_replay():
    from boundary import main_blocks
    saved = json.loads((HERE/"results/threshold.json").read_text())
    assert threshold.middle(*main_blocks(HERE/"weights")) == saved["main"]


def test_sweep_pivot_sign(monkeypatch):
    import numpy as np
    from sweep import det_sign

    def exception(_):
        raise FloatingPointError("backend diagnostic")

    monkeypatch.setattr(np.linalg, "slogdet", exception)
    assert det_sign(np.array([[0., 2.], [1., 3.]])) == -1
    assert det_sign(np.array([[0., -2.], [1., 3.]])) == 1
    assert det_sign(np.diag([-2., 3., -4.])) == 1
