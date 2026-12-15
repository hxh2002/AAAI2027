"""Single, fixed-size n1024 holdout for ideal Haar input. Replay needs only Python.
The recorded binary payload was drawn once as 640000 bytes from os.urandom.
Interpretation assumes independent uniform 64-bit words. Do not pool with E4.
"""

from core import T, F, load, HERE, check, det, check_min, sha256, struct
from paths import evaluate
from math import comb
from collections import Counter

N = 10000


def atan(q):
    t = F(1, q)
    return sum((-1) ** i * t ** (2 * i + 1) / (2 * i + 1) for i in range(36)), t**73 / 73


def pi():
    a, b = atan(5)
    c, d = atan(239)
    z = 16 * a - 4 * c
    check(16 * b + 4 * d < F(1, T), "Machin remainder")
    return z


def cells(raw):
    z = pi()
    for row in struct.iter_unpack("<8Q", raw):
        # Interval midpoint pi*(2k+1-2^64)/2^64 with 2 fixed-point units
        # for approximation and flooring, plus pi/2^64 < 4/2^64.
        yield [int((z * T * (2 * k + 1 - 2**64)) // 2**64) for k in row], [4 * (T >> 64) + 2] * 8


def hit(x, E, w, K):
    for t in range(1, 11):
        A, sq, x, E = evaluate(x, E, w, K)
        if det(A) < 0:
            try:
                check_min(A, sq)
            except ArithmeticError:
                continue  # unverified, never a success
            return t
    return 0


def passes(miss, p, q):
    # P_{p/q}(success count >= N-miss) < 1/100, tested entirely over integers.
    S = sum(comb(N, j) * (q - p) ** j * p ** (miss - j) for j in range(miss + 1))
    return 100 * S * p ** (N - miss) < q**N


def lower(miss):
    # Lower endpoint rounded down on a grid of 1/100000. Single one-sided 99% bound.
    a, b = 0, 100000
    while b - a > 1:
        c = (a + b) // 2
        if passes(miss, c, 100000):
            a = c
        else:
            b = c
    return a


def main():
    raw = (HERE / "holdout.u64").read_bytes()
    check(
        len(raw) == N * 64
        and sha256(raw).hexdigest() == (HERE / "holdout.sha256").read_text().strip(),
        "holdout",
    )
    w, K = load("1024")
    counts = Counter(hit(x, E, w, K) for x, E in cells(raw))
    print(
        "n1024 fixed holdout. First certified hit counts, steps 1,...,10:",
        [counts[i] for i in range(1, 11)],
    )
    print("hit / total", N - counts[0], N, "misses including any uncertified", counts[0])
    print(
        "Exact binomial lower endpoint on 1/100000 grid, 99% one-sided:",
        lower(counts[0]),
        "/ 100000",
    )
    print(
        "Ideal Haar inputs, conditional on uniform independent cell indices. Not a sampler seed claim."
    )


if __name__ == "__main__":
    main()
