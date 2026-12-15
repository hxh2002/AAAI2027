"""Recount all 48,800 archived E2 rows or regenerate a selected trajectory bank."""

from core import HERE, check
import numpy as np, sys, argparse, json


def summary(rows):
    result = []
    for rk, n in sorted(set(map(tuple, rows[:, :2].tolist()))):
        a = rows[(rows[:, 0] == rk) & (rows[:, 1] == n)].astype(int)
        check(len(a) == 160 * n and len(set(map(tuple, a[:, 2:5]))) == 160 * n, "sweep size")
        f = a[:, 5]
        p = a[:, 6]
        m = f * p
        check(np.all(abs(m) == 1), "zero sign")
        result.append(
            dict(
                method="RK4" if rk else "Euler",
                N=n,
                total=len(a),
                full=int((f < 0).sum()),
                factor=int((p < 0).sum()),
                main=int((m < 0).sum()),
                both=int(((p < 0) & (m < 0)).sum()),
            )
        )
    return result


def det_sign(matrix):
    """Numerical diagnostic only. Recheck floating-point exceptions via LU pivots."""
    check(np.isfinite(matrix).all(), "non-finite Jacobian")
    try:
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            sign, logabs = np.linalg.slogdet(matrix)
        if abs(sign) == 1 and np.isfinite(logabs):
            return int(sign)
    except FloatingPointError:
        pass
    from scipy.linalg import lu_factor

    lu, pivots = lu_factor(matrix)
    diagonal = np.diag(lu)
    check(np.isfinite(lu).all() and np.all(diagonal != 0), "singular or non-finite LU")
    swaps = np.count_nonzero(pivots != np.arange(len(pivots)))
    negatives = np.count_nonzero(diagonal < 0)
    return -1 if (swaps + negatives) % 2 else 1


def regenerate(source, weights, scheme, count):
    from generate import setup
    from cdgauge_v5.core import jacobian, rk4_jacobian, euler_map, rk4_map

    _, field = setup(weights)
    data = source["states"]
    old = source["rows"]
    rows = []
    for rk, N in sorted(set(map(tuple, old[:, :2].tolist()))):
        if scheme != "all" and scheme != ("rk4" if rk else "euler") + str(N):
            continue
        step = rk4_map if rk else euler_map
        h = 1 / N
        for j, x0 in enumerate(data.reshape(-1, 1032)[:count]):
            c = j // 16
            x = x0.copy()
            for t in range(N):
                A = rk4_jacobian(field, x, h, c) if rk else np.eye(1032) + h * jacobian(field, x, c)
                full = det_sign(A)
                factor = det_sign(A[-8:, -8:])
                rows.append([rk, N, c, j % 16, t, int(full), int(factor)])
                x = step(field, x, h, c)
    check(bool(rows), "unknown scheme")
    orig = {tuple(r[:5]): tuple(r[5:]) for r in old.tolist()}
    mismatch = sum(orig[tuple(r[:5])] != tuple(r[5:]) for r in rows)
    print("computed", len(rows), "rows, mismatches", mismatch)
    check(mismatch == 0, "sweep differences")
    if count == 160:
        print(json.dumps(summary(np.array(rows)), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights")
    p.add_argument("--scheme", default="all", help="all, euler100, rk410, ...")
    p.add_argument("--count", type=int, default=160, choices=range(1, 161))
    a = p.parse_args()
    z = np.load(HERE / "data/sweep.npz")
    if a.weights:
        regenerate(z, a.weights, a.scheme, a.count)
    else:
        print(json.dumps(summary(z["rows"]), indent=2))
