"""Exact phase search, mixed columns, and legacy general-phase replay."""

from core import F, T, det, check, load, HERE, check_min, PINS
from charts import DATA, center, U
from paths import evaluate
from collections import Counter
import json, sys


def audit(n, weights):
    w, K = load(n, weights)
    signs = []
    for m in range(128):
        b = format(m, "08b")
        A = center(K, [2 * int(t) for t in b])
        if det(A) < 0:
            signs.append(b)
    b = DATA[n][0]
    check(b in signs, "center")
    A = center(K, [2 * int(t) for t in b])

    # Endpoints in units of 1/(100*T).
    def ep(h):
        return [[h * A[i][j] + (10 - h) * U * int(i == j) for j in range(8)] for i in range(8)]

    L, R = ep(9), ep(11)
    mixed = [0] * 9
    for m in range(256):
        M = [[R[i][j] if (m >> j) & 1 else L[i][j] for j in range(8)] for i in range(8)]
        mixed[m.bit_count()] += det(M)
    check(max(mixed) < 0, "wide band")
    print(
        n,
        "binary negatives",
        len(signs),
        "of 128",
        "mixed sums / (100*T)^8",
        [round(float(F(v, (100 * T) ** 8)), 7) for v in mixed],
    )


def legacy():
    counts = Counter()
    for r in json.loads((HERE / "data/legacy.json").read_bytes()):
        n = r["width"]
        w, K = load(n)
        check(abs(F(float.fromhex(r["h"])) - F(1, 10)) < F(2, 10**9), "step")
        vals = [F(float.fromhex(a)) * T for a in r["phase"]]
        check(all(x.denominator == 1 for x in vals), "dyadic phase")
        A, sq, _, _ = evaluate([int(a) for a in vals], [0] * 8, w, K)
        check_min(A, sq)
        check(det(A) < 0, "archive sign")
        counts[n] += 1
    check(counts == {"1024": 8, "2048": 5, "4096": 7}, "archive counts")
    print("replayed", dict(counts))


if __name__ == "__main__":
    for n in PINS:
        audit(n, sys.argv[1] if len(sys.argv) > 1 else None)
    legacy()
