"""Certify all 90,000 step signs. No floating point in decisions.
Run python paths.py [--weights path] [--width 1024] [--save file.csv].
"""

from core import T, I, F, PINS, check, load, initial, det, check_min
from collections import Counter
from math import factorial
import argparse, csv

T2 = T * T
# h in [0.1-2e-9,0.1+2e-9], independently at each step.
D = (T + 500000000 - 1) // 500000000


def ceil(x, y=T):
    return -((-x) // y)


def trig(x):
    # e^(ix/8) via nested Taylor. Complex error <=(sqrt(2)*e+1)/T < 6/T.
    check(abs(x) <= 8 * T and factorial(31) > T, "trig domain")
    a, b = T, 0
    for k in range(30, 0, -1):
        a, b = T - (x * b // (8 * T * k)), x * a // (8 * T * k)
    # Three squarings, error recurrence E' <= 3E+2/T -> 188/T.
    for _ in range(3):
        a, b = (a * a - b * b) // T, (2 * a * b) // T
    return a, b


def evaluate(x, E, omega, K):
    # All returned arrays have scale T. E holds componentwise state radii.
    cs = list(map(trig, x))
    A = []
    next_x = []
    next_E = []
    eta2 = 0
    for i in I:
        a, b = cs[i]
        r = [0] * 8
        g = omega[i] * T2
        eff = second = diag = 0
        for j, k in enumerate(K[i]):
            if j == i:
                continue
            u, v = cs[j]
            # Difference trig from complex product, no truncation here.
            # Absolute error <1024/T for each component.
            g += k * (a * v - b * u)
            r[j] = k * (a * u + b * v) // (10 * T2)
            e = E[i] + E[j]
            # Off-diagonal at the center: floor plus trig error.
            off = 1 + ceil(abs(k) * 1024, 10 * T)
            # Add phase variation and step-size uncertainty.
            bound = off + ceil(abs(k) * (e + 10 * D), 10 * T)
            eta2 += bound * bound
            diag += bound
            eff += off * e
            second += abs(k) * (e * e + 20 * D * e)
        r[i] = T - sum(r)
        A.append(r)
        eta2 += diag * diag
        next_x.append(x[i] + g // (10 * T2))
        # h0=1/10. Propagate the signed center linearization, the
        # off-diagonal center error times |dx_j-dx_i|, quadratic Taylor
        # remainder, and variation dh*g(actual). Row sum of |K| < 17.
        l = sum(abs(z) * t for z, t in zip(r, E)) + eff
        rnd = 1 + ceil(17 * 1024, 10) + ceil(D * 17 * 1024, T)
        next_E.append(rnd + ceil(l) + ceil(second, 20 * T2) + ceil(D * abs(g), T * T2))
    return A, eta2, next_x, next_E


# Approximate last-step preimages for the two all-positive sign strings in n1024.
# Numerators with denominator 10^9. Only the tests below are trusted.
EXTRA = {
    478: (
        3304430811,
        -946371762,
        1556579387,
        2957357429,
        -1635372949,
        3416034414,
        3587520937,
        4343548772,
    ),
    1975: (
        -3071981425,
        -191756664,
        -3455605379,
        653246616,
        -519380238,
        3632117992,
        2902797223,
        -2987015312,
    ),
}


def extra(j, x9, e9, x10, e10, w, K):
    # Target is the actual (uncertain) final factor output.
    z = [t * T // 10**9 for t in EXTRA[j]]
    A, eta, u, e = evaluate(z, [0] * 8, w, K)
    # sigma_min(A/T) > .03. The exact derivative differs by at most
    # sqrt(eta)/T at the center, then by <= 14*r on the r-ball in 2-norm.
    # 14 follows from 2*.101*17*sqrt(2) < 5 in inf-norm times sqrt(8).
    check_min(A, ceil(9 * T2, 10000))
    check(eta * 10**8 < T2, "center perturbation .0001")
    check(det(A) < 0, "center orientation")
    res2 = sum((abs(a - b) + c + d) ** 2 for a, b, c, d in zip(x10, u, e10, e))
    # r=1/1000. clearance >= .0299*r-7*r^2 = .0000229
    # r=1/1000 also implies a distinct partner even after projection.
    check(res2 * 10**14 < 229**2 * T2, "last-step target outside inverse chart")
    check(
        any(abs(a - b) - c > T // 10 and abs(a - b) + c < 5 * T for a, b, c in zip(z, x9, e9)),
        "separation",
    )
    return res2


def audit(n, weights, writer):
    w, K = load(n, weights)
    rows = []
    extras = []
    negs = [0] * 10
    fixed = initial()
    for j, x in enumerate(fixed):
        E = [0] * 8
        hits = []
        for t in range(10):
            A, eta, y, B = evaluate(x, E, w, K)
            try:
                check_min(A, eta)
            except ArithmeticError as e:
                raise ArithmeticError((n, j, t, "singular gap check")) from e
            d = det(A)
            check(d != 0, "zero center")
            hits.append(int(d < 0))
            negs[t] += hits[-1]
            if t == 9 and n == "1024" and not any(hits):
                r = extra(j, x, E, y, B, w, K)
                extras.append(j)
                print(
                    "extra negative inverse chart",
                    j,
                    "squared residual <",
                    1 + ceil(10**14 * r, T2),
                    "* 10^-14",
                )
            x, E = y, B
        rows.append(hits)
        if writer:
            writer.writerow(
                [
                    n,
                    20261025 + j // 1000,
                    (j // 100) % 10,
                    j % 100,
                    "".join(map(str, hits)),
                    sum(hits),
                    int(j in extras),
                ]
            )
    hist = Counter(map(sum, rows))
    print("width", n, "archives", len(rows), "negative at each step", negs)
    print("hit counts (0 to 10)", [hist[t] for t in range(11)])
    print("hit by step", [sum(any(r[:k]) for r in rows) for k in range(1, 11)])
    print(
        "negative steps",
        sum(negs),
        "odd parity",
        sum(sum(r) % 2 for r in rows),
        "any",
        3000 - hist[0],
        "with extra",
        3000 - hist[0] + len(extras),
    )
    print("by seed (any)", [sum(any(r) for r in rows[t : t + 1000]) for t in range(0, 3000, 1000)])
    if n == "1024":
        check(extras == list(EXTRA), "unexpected all-positive rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", choices=list(PINS))
    p.add_argument("--weights")
    p.add_argument("--save", type=argparse.FileType("x"))
    a = p.parse_args()
    writer = csv.writer(a.save) if a.save else None
    if writer:
        writer.writerow(
            [
                "width",
                "source_seed",
                "source_class",
                "within_class_row",
                "step_1_to_10_negative",
                "hit_count",
                "additional_chart",
            ]
        )
    for n in ([a.width] if a.width else PINS):
        audit(n, a.weights, writer)
    if a.save:
        a.save.close()
    print("PASS. Real Euler paths for independent per-step |h-0.1| <= 2e-9.")
