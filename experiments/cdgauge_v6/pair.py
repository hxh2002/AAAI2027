"""E5. A full 1,032-dimensional fixed point enclosure using integer arithmetic."""

import sys, json, numpy as np
from core import HERE, T, F, check, sha256, load
from paths import trig
from population import pi
from boundary import main_blocks, U, dot

H = F(3602879701896397, 36028797018963968)
R = F("3.5e-12")
A = 2**26
B = 2**22
d = 1032


def inputs():
    data = (HERE / "data/pair.f64").read_bytes()
    check(
        sha256(data).hexdigest()
        == "afe159590a3783a1d499341aa2cb6dc9b95152a0c5b8a31679a29af381f0091c",
        "pair",
    )
    return np.frombuffer(data, "<f8").reshape(2, d)


def verify(folder):
    K, D = main_blocks(folder)
    _, k = load("1024", folder)
    M = np.zeros((d, d), dtype=np.int64)
    M[:1024, :1024] = K
    M[:1024, 1024:] = D[4]
    for i, row in enumerate(k):
        for j, l in enumerate(row):
            check(l * U % T == 0, "factor precision")
            M[1024 + i, 1024 + j] = l * U // T
    S = F(int(abs(M).sum(1).max()), U)
    check(S < F("216.361") and np.all(M.diagonal() == 0), "row cap")
    a, b = inputs()

    def center(x):
        vals = []
        for v in x:
            r = F(float(v)) * T
            check(r.denominator == 1 and abs(r) < F("3.14") * T, "exact phase")
            vals.append(r.numerator)
        return vals

    p, q = center(a), center(b)
    check(max(abs(x - y) for x, y in zip(p, q)) > T, "separation")
    f = b.astype("f")
    l = np.nextafter(f, np.float32(-np.inf))
    u = np.nextafter(f, np.float32(np.inf))
    md = min(
        min(
            F(float(v)) - (F(float(lo)) + F(float(mid))) / 2,
            (F(float(hi)) + F(float(mid))) / 2 - F(float(v)),
        )
        for lo, mid, hi, v in zip(l, f, u, b)
    )
    check(md > R, "rounding cell")
    P = list(map(trig, p))
    Q = list(map(trig, q))
    J = np.zeros((d, d), dtype=np.int64)
    res = []
    wind = []
    pi0 = pi()
    num, den = H.numerator, H.denominator * U * T * T
    for i in range(d):
        ca, sa = P[i]
        cb, sb = Q[i]
        r = 0
        for j, w in enumerate(M[i].tolist()):
            if not w:
                continue
            xa, ya = P[j]
            xb, yb = Q[j]
            r += w * (cb * yb - sb * xb - ca * ya + sa * xa)
            J[i, j] = ((cb * xb + sb * yb) * w * num * A) // den
        J[i, i] = A - int(J[i].sum())
        g = F(q[i] - p[i], T) + F(r * num, den)
        t = round(-g / (2 * pi0))
        res.append(((g + 2 * t * pi0) * T) // 1)
        wind.append(t)
    check(sum(wind[:1024]) == 0 and max(map(abs, wind)) == 1, "winding")
    # The only floating-point proposal. On acceptance its stored integer
    # entries alone suffice, regardless of how the proposal was formed.
    L = np.rint(np.linalg.inv(J / A) * B).astype(np.int64)
    check(int(abs(L).max()) < 2**36 and int(L.min()) > -(2**36), "inverse cap")
    normL = int(abs(L).sum(1).max())
    check(normL * int(abs(J).max()) + A * B < 2**63, "no product overflow")
    G = np.eye(d, dtype=np.int64) * (A * B) - L @ J.copy(order="F")
    check(int(abs(G).max()) * d < 2**63, "no row sum overflow")
    eta = F(int(abs(G).sum(1).max()), A * B)
    qnorm = F(normL, B)
    eps = F(1024, T)
    dJ = 2 * (H * S * eps + F(d - 1, A))
    dg = 2 * H * S * eps + F(3, T)
    drift = F(max(abs(dot(row, res)) for row in L.tolist()), B * T) + qnorm * dg
    lips = eta + qnorm * (dJ + 4 * H * S * R)
    check(drift < F("3.3e-12") and lips < F("0.015") and drift + lips * R < R, "contraction")
    print(
        json.dumps(
            dict(
                cube=float(R),
                max_abs_row=float(S),
                margin32=float(md),
                winding_nonzero=sum(map(abs, wind)),
                main_sum=sum(wind[:1024]),
                inverse_norm=float(qnorm),
                matrix_residual=float(eta),
                correction_upper=float(drift),
                contraction_upper=float(lips),
                nonzero_indices={i: v for i, v in enumerate(wind) if v},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    verify(sys.argv[1])
