"""A targeted full-state obstruction and a global positive certificate.
Only integer inequalities decide. A Cholesky factor is an untrusted proposal.
"""

from pathlib import Path
import sys, json
import numpy as np
from zipfile import ZipFile
from core import check, F, load, T

n = 1024
U = 2**48


def main_blocks(folder):
    load("1024", folder)

    def read(i, shape):
        a = np.frombuffer(z.read("final/data/" + str(i)), "<f4").reshape(shape).astype("d")
        b = (a * U).astype(np.int64)
        check(np.all(b / U == a) and np.max(np.abs(a)) < 16, "exact dyadic range")
        return b

    with ZipFile(Path(folder) / "cifar10_n1024.pt") as z:
        K = read(1, (n, n))
        D = read(4, (10, n, 8))
        np.fill_diagonal(K, 0)
    return K, D


def gram_upper(K):
    # floor to 20 bits. Bound defect in Frobenius norm. Rows of the
    # integer Gram matrix are summed only after checking the entry cap.
    q = 2**20
    A = K // (U // q)
    check(int(abs(A).max()) ** 2 * n < 2**63, "Gram accumulator")
    G = A.T @ A.copy(order="F")
    check(int(abs(G).max()) * n < 2**63, "Gram row sum")
    L = int(abs(G).sum(1).max())
    check(L < (52 * q - n) ** 2, "K norm <52")
    return L


def prove_positive(K, R, level):
    # Precision of the stored K allows an exact integer symmetrization.
    check(not np.any((K + K.T) % 2), "symmetrization")
    B = (K + K.T) // 2 + np.diag(level * U - R)
    q = 2**20
    C = np.rint(q * np.linalg.cholesky(B / U - 0.25 * np.eye(n))).astype(np.int64)
    check(int(abs(C).max()) ** 2 * n < 2**63, "Gram accumulator")
    V = C @ C.T
    check(int(abs(V).max()) < 300 * q * q, "Gram scaling")
    Y = B - V * (U // (q * q))
    check(int(abs(Y).max()) * n < 2**63, "row sum")
    margin = int((2 * np.diag(Y) - abs(Y).sum(1)).min())
    check(margin > 0, "residual not strictly diagonally dominant")
    return margin / U


def dot(a, b):
    return sum(int(x) * int(y) for x, y in zip(a, b))


def pair_bound(K, D, R):
    """A simultaneous diagonal bound. Active row i and distinct row j.
    q K entries differ from their floors by <1. Per term, use integer
    c >= sqrt(a^2+b^2), so sqrt(a^2+b^2+2ab t) <= c+ab t/c.
    Three q-grid units cover two floors and one coefficient rounding.
    """
    q = 1 << 14
    A = K // (U // q)
    check(int(abs(A).max()) <= 16 * q, "pair range")
    active = np.flatnonzero(R > 209 * U)
    d = abs(D).sum(2).max(0)
    best = 0
    for i in active:
        b = A[i]
        T = A * A + b * b
        c = np.ceil(np.sqrt(T)).astype(np.int64).clip(min=1)
        check(c.max() < 32 * q and np.all(c * c >= T), "square roots")
        t = (A * b // c).sum(1)
        s = c.sum(1) + abs(t) + 3 * n
        check(int(s.max()) * (U // q) + 2 * int(d.max()) < 2**63, "pair row range")
        row = s * (U // q) + d + d[i]
        row[i] = 0
        best = max(best, int(row.max()))
    check(best < 357 * U, "two-row bound")
    W = (K + K.T) // 2
    sq = max(dot(r, r) for r in W)
    check(sq < 35 * U * U and int(R.max()) * 1000 < 218279 * U, "positive Schur data")
    check(F(219) - F("218.279") > F(35, 219 - (357 - 209) - 9), "positive Schur gap")
    return dict(active=len(active), pair_upper=best / U, max_sym_row_sq=sq / U**2)


def main(folder):
    K, D = main_blocks(folder)
    g = gram_upper(K)
    R = abs(K).sum(1) + abs(D).sum(2)
    check(int(R.max()) < 219 * U, "row bound")
    rows_K, cols_K = abs(K).sum(1), abs(K).sum(0)
    bound = max(int((rows_K + z).max()) * int((cols_K + z).max()) for z in R)
    check(bound < (427 * U) ** 2, "elementary 427 bound")
    margin = prove_positive(K, R.max(0), 221)
    lower = prove_positive(K, np.zeros(n, dtype=np.int64), 9)
    cert = pair_bound(K, D, R.max(0))
    _, H = load("1024", folder)
    rows = [sum(map(abs, r)) for r in H]
    cols = [sum(map(abs, r)) for r in zip(*H)]
    check(2 * max(rows) * max(x + y for x, y in zip(rows, cols)) < (36 * T) ** 2, "factor norm")
    results = []
    for c in range(10):
        i = int(R[c].argmax())
        s = np.where(K[i] >= 0, 1, -1)
        t = np.where(D[c, i] >= 0, 1, -1)
        a = s * (K @ s + D[c] @ t)
        check(a[i] == R[c, i], "alignment")
        a[i] = 0
        check(int(abs(a).max()) < 38 * U, "other diagonals")
        b = K[i]
        d = K[:, i]
        check(dot(b, b) * dot(d, d) < 66**2 * U**4 and abs(dot(b, d)) < 6 * U * U, "cross terms")
        # B = N I + E has ||E|| < 90. At 100..200 use 66/(N-90).
        # Above 200 use the first resolvent term and the sharper correction.
        r = F(int(R[c, i]), U)
        m = int(r)

        def err(k):
            return F(6, k) + F(66 * 90, k * (k - 90))

        if m + err(m) >= r:
            m -= 1
        check(200 + F(66, 10) < r and 200 + err(200) < r and m + err(m) < r, "Schur sign")
        # N + err(N) is convex on [200,m]. Thus every real N in [100,m] works.
        results.append(
            dict(
                label=c,
                row=i,
                row_sum=float(r),
                max_other=float(abs(a).max() / U),
                end=m,
                schur_upper=float(m + err(m) - r),
            )
        )
    check(min(z["end"] for z in results) == 214 and results[7]["end"] == 218, "endpoints")
    print(
        json.dumps(
            dict(
                elementary_bound_squared_numerator=str(bound),
                elementary_bound_denominator=str(U**2),
                gram_max_row=g,
                spd_residual_margin=margin,
                simple_positive_from=221,
                positive_from=219,
                shift9_margin=lower,
                simultaneous=cert,
                negative_from=100,
                classes=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
