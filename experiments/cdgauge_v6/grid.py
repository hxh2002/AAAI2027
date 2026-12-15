"""Independently handle the exact dyadic differences of the native time grid.
Use --torch to compare against torchdiffeq 0.2.5 on CPU before replay.
"""

from core import HERE, T, check, det, check_min, initial, load, PINS, I
from paths import trig, ceil
import csv, struct, json, sys


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def times():
    t = [f32(j * f32(0.1)) for j in range(10)] + [1.0]
    return [f32(y - x) for x, y in zip(t, t[1:])]


def step(x, E, w, K, h):
    # h and x use the grid T. No step uncertainty in this calculation.
    cs = list(map(trig, x))
    A = []
    sq = 0
    y = []
    V = []
    for i, (a, b) in enumerate(cs):
        r = [0] * 8
        g = w[i] * T * T
        diag = eff = quad = 0
        for j, k in enumerate(K[i]):
            if j == i:
                continue
            u, v = cs[j]
            c = k * h
            e = E[i] + E[j]
            r[j] = c * (a * u + b * v) // T**3
            g += k * (a * v - b * u)
            off = 1 + ceil(abs(c) * 1024, T**2)
            bound = off + ceil(abs(c) * e, T**2)
            sq += bound**2
            diag += bound
            eff += off * e
            quad += abs(c) * e * e
        r[i] = T - sum(r)
        sq += diag**2
        A.append(r)
        y.append(x[i] + h * g // T**3)
        V.append(
            1
            + ceil(17 * 1024 * h)
            + ceil(sum(abs(p) * q for p, q in zip(r, E)) + eff)
            + ceil(quad, 2 * T**3)
        )
    check_min(A, sq)
    return int(det(A) < 0), y, V


def main():
    ts = times()
    check(sum(ts) == 1, "grid horizon")
    if "--torch" in sys.argv:
        import torch
        from torchdiffeq._impl.solvers import FixedGridODESolver

        grid = FixedGridODESolver._grid_constructor_from_step_size(0.1)(
            None, None, torch.linspace(0, 1, 11, dtype=torch.float32)
        )
        check(torch.diff(grid).tolist() == ts, "torch grid mismatch")
    r = {"dt_hex": [v.hex() for v in ts]}
    with open(HERE / "results/signs.csv") as fp:
        old = list(csv.DictReader(fp))
    for n in PINS:
        w, K = load(n)
        flips = []
        hits = odd = 0
        rows = [x["step_1_to_10_negative"] for x in old if x["width"] == n]
        for j, x in enumerate(initial()):
            E = [0] * 8
            s = []
            for i, t in enumerate(ts):
                d, x, E = step(x, E, w, K, int(t * T))
                s.append(d)
                if int(rows[j][i]) != d:
                    flips.append([j, i + 1])
            hits += bool(sum(s))
            odd += sum(s) % 2
        r[n] = dict(any=hits, odd=odd, changes=flips)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
