"""Regression, independent arithmetic and failure-path checks on small inputs."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist
import json
from core import HERE, T, PINS, load, check_min, det
from charts import center, DATA
from population import lower, passes
from quality import inputs, KEYS, recall, replicate
from sweep import summary


def test_negative_control():
    I = np.eye(8, dtype=int).tolist()
    assert det(I) == 1
    I[0], I[1] = I[1], I[0]
    assert det(I) == -1
    I[0] = I[1]
    assert det(I) == 0
    with pytest.raises(ArithmeticError):
        check_min(I, 0)


@pytest.mark.parametrize("width", list(PINS))
def test_binary_reversal(width):
    w, K = load(width)
    d = DATA[width]
    p = [int(x) * 2 for x in d[0]]
    A = center(K, p)
    assert all(sum(r) == 10 * T for r in A)
    assert det(A) < 0
    assert np.linalg.slogdet(np.asarray(A, dtype=float) / (10.0 * T))[0] == -1
    assert center(K, [x + 1 for x in p]) == A
    count = sum(det(center(K, [int(x) * 2 for x in format(i, "08b")])) < 0 for i in range(128))
    assert count == {"1024": 27, "2048": 10, "4096": 21}[width]


def test_boxes():
    assert lower(10) == 99798
    assert passes(10, 99798, 100000) and not passes(10, 99799, 100000)


def test_bank():
    x = np.load(HERE / "data/sweep.npz")
    r = summary(x["rows"])
    assert sum(a["total"] for a in r) == 48800
    assert r == json.loads((HERE / "results/sweep.json").read_bytes())


def test_quantized_panels():
    rows = list(inputs(HERE / "data/pixels.npz"))
    z = np.load(HERE / "results/examples.npz")
    for k in KEYS:
        np.testing.assert_array_equal(z[k], rows[0][k][::100])
    expected = [1595, 2782, 0]
    assert [
        sum((x[KEYS[i]] == x[KEYS[j]]).all((1, 2, 3)).sum() for x in rows)
        for i, j in ((0, 1), (2, 3), (0, 2))
    ] == expected


def test_recall_matches_scipy():
    rng = np.random.default_rng(431)
    x = rng.normal(size=(63, 5))
    x[:5] = x[6]
    y = rng.normal(size=(720, 5))
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    r = np.sort(d, axis=1)[:, 4]
    assert recall(x, y) == (cdist(y, x) <= r).any(axis=1).mean()


def test_resample_pipeline(tmp_path):
    rng = np.random.default_rng(427)
    ref = rng.normal(size=(63, 4))
    x = rng.normal(size=(3000, 4))
    replicate({k: x for k in KEYS}, ref, ref.mean(0), np.cov(ref, rowvar=False), 2, "cpu", tmp_path)
    assert np.allclose(np.loadtxt(tmp_path / "paired.csv", delimiter=","), 0, atol=1e-9)


def test_class_tail():
    x = json.loads((HERE / "results/boundary.json").read_bytes())
    assert x["positive_from"] == 219
    assert max(a["end"] for a in x["classes"]) + 1 == x["positive_from"]
    assert min(a["end"] for a in x["classes"]) == 214
    assert x["simultaneous"]["active"] == 287 and x["simultaneous"]["pair_upper"] < 357


def test_paired_statistics():
    from observables import summarize

    s = summarize(HERE / "results")
    assert s["step_hits"] == 21724 and s["total"] == 3000
    assert abs(s["state"]["spearman_rgb"] - 0.32842) < 0.00001
    assert abs(s["conditioning"]["spearman_rgb"] - 0.11741) < 0.00001
    assert len(s["state_deciles"]) == 10


def test_checkpoint_metadata():
    from checkpoint import inspect

    pinned = json.loads((HERE / "results/checkpoints.json").read_bytes())
    assert pinned["1024"] == inspect("1024", HERE / "weights")


def test_report(tmp_path):
    from report import run

    run(tmp_path)
    x = np.loadtxt(tmp_path / "prefix.csv", delimiter=",", skiprows=1)
    assert x[9, 3:].tolist() == [2998, 1464, 2]
    assert x[19, 3:].tolist() == [2239, 1475, 0]
    assert x[29, 3:].tolist() == [2783, 1519, 0]
