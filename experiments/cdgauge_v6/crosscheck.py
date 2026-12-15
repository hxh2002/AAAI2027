"""Independent FP64 diagnostics. Not used in certified decisions."""

from pathlib import Path
import csv, json, numpy as np
from scipy.stats import beta
from scipy.optimize import root

d = Path(__file__).resolve().parent
blocks = json.loads((d / "params.json").read_bytes())
table = list(csv.DictReader((d / "results/signs.csv").open()))
y0 = np.fromfile(d / "phases.f32", "<f4").reshape(3000, 8).astype("d")


def step(y, h):
    return y + h * (om + (K * np.sin(y[..., None, :] - y[..., :, None])).sum(axis=-1))


def deriv(y, h):
    J = K * np.cos(y[..., None, :] - y[..., :, None])
    return np.eye(8) + h * (J - np.eye(8) * J.sum(axis=-1)[..., None, :])


def run(y, hs):
    out = []
    for h in hs:
        out.append(np.linalg.det(deriv(y, h)) < 0)
        y = step(y, h)
    return np.column_stack(out)


for n, (w, k) in blocks.items():
    K = np.frombuffer(bytes.fromhex(k), "<f4").astype("d").reshape(8, 8)
    om = np.frombuffer(bytes.fromhex(w), "<f4").astype("d")
    signed = np.array(
        [[int(t) for t in row["step_1_to_10_negative"]] for row in table if row["width"] == n]
    )
    for hs in [[0.1] * 10, [0.1 - 2e-9] * 10, [0.1 + 2e-9] * 10, [0.1 - 2e-9, 0.1 + 2e-9] * 5]:
        np.testing.assert_array_equal(run(y0, hs), signed)
    print(n, "step signs agree for all four diagnostic schedules")
    if n == "1024":
        hits = signed.sum(axis=1)
        print("at least k hits for k=1,...,10", [(hits >= i).sum().item() for i in range(1, 11)])
        print("cumulative hits", (signed.cumsum(axis=1) > 0).sum(axis=0))
        print("odd parity", (signed.cumsum(axis=1) % 2).sum(axis=0))
        for j in np.flatnonzero(hits == 0):
            x = y0[j].copy()
            for t in range(9):
                x = step(x, 0.1)
            y = step(x, 0.1)
            r = root(
                lambda z: step(z, 0.1) - y,
                x + np.random.default_rng(2).normal(size=8),
                jac=lambda z: deriv(z, 0.1),
            )
            print(
                "extra row",
                j,
                "approximate preimage in nanoradians",
                np.rint(1e9 * r.x).astype(int).tolist(),
            )
        cells = np.fromfile(d / "holdout.u64", "<u8").reshape(-1, 8)
        vals = cells.astype("d") * 2.0**-63 * np.pi - np.pi
        yes = int(run(vals, [0.1] * 10).any(axis=1).sum())
        print(
            "holdout hits",
            yes,
            "independent one-sided lower limit",
            beta.ppf(0.01, yes, len(vals) + 1 - yes),
        )
