"""Exact checks for the common witness, the terminal error gaps and locking.
Run python charts.py [directory_of_original_pt_files]. Python standard library.
"""

from core import T, I, F, det, check, check_min, load, PINS
import sys

# bits, upper bound on J, lower bound at h=1/10, lower bound for band, r, clearance
DATA = {
    "1024": ("01000000", 36, "0.1844", "0.170", "0.21", "0.024"),
    "2048": ("00000011", 29, "0.1006", "0.089", "0.17", "0.010"),
    "4096": ("01110011", 26, "0.1527", "0.140", "0.22", "0.021"),
}
U = 10 * T


def center(K, q):
    # D Phi at pi*q/2 scaled by U at h=1/10.
    A = [[K[i][j] * (1, 0, -1, 0)[(int(q[j]) - int(q[i])) % 4] for j in I] for i in I]
    for i in I:
        A[i][i] = U - sum(A[i])
    return A


def sub(A, idx):
    # Each block preserves constants. Eliminate one reference coordinate.
    p = idx[-1]
    a = idx[:-1]
    m = len(a)
    B = [[int(i == j) for j in I] for i in I]
    for i in range(m):
        for j in range(m):
            B[i][j] = A[a[i]][a[j]] - A[p][a[j]]
    return F(det(B), U**m)


def square(l):
    return sum(v * v for v in l)


def locking(om, K):
    from paths import evaluate

    # integers rounded down on the fixed grid
    z = [
        v * T // 10**8
        for v in (0, 305919715, -239273834, -60753376, 49870152, -35286466, -29455811, -4192902)
    ]
    A, eta, y, e = evaluate(z, [0] * 8, om, K)
    # evaluate was computed for a narrower interval containing h=0.1.
    d = [a - b for a, b in zip(y, z)]
    check(
        4 * square([8 * v - sum(d) for v in d]) * 10**12 < (8 * T) ** 2
        and 4 * square(e) * 10**12 < T * T,
        "defect",
    )
    check(eta * 10**12 < T * T, "Jacobian error")
    # Constants preserved exactly, so PAP = PA. PA annihilates constants.
    V = 8 * T
    B = [[8 * A[i][j] - sum(row[j] for row in A) for j in I] for i in I]
    C = [[v + T for v in row] for row in B]  # PAP + 11^T / 8
    check(det(C) < 0, "locking orientation")
    check_min(C, (371**2 * V * V + 10**8 - 1) // 10**8)
    L = [
        [((8949 * V) ** 2 if i == j else 0) - 10**8 * sum(row[i] * row[j] for row in B) for j in I]
        for i in I
    ]
    det(L, True)
    # min > .0371-1e-6 > .037 and norm < .8949+1e-6 < .895 on H.
    delta = F(".01") * (1 + F(".895")) + F("5.15") * F(".003")
    check(delta < F(".037") and F(".895") + delta < F(".93"), "locking margin")
    check(F("1.01e-6") + F(".93") * F(".003") < F(".003"), "trapping")
    print("1024 locking: projected residual < 1e-6, .037 < min singular, max < .895 at center.")
    print(
        "All h in [.099,.101] trap radius .003, reverse orientation and contract on quotient by < .93."
    )


def audit(n, folder):
    w, K = load(n, folder)
    A = center(K, "02111020")
    d = sub(A, [0, 1, 5, 6, 7])
    e = sub(A, [2, 3, 4])
    check(d * e == F(det(A), U**8) < 0, "common sign")
    check_min(A, (U * U + 2499) // 2500)  # >0.02
    print(n, "shared 5+3 dets (display only)", float(d), float(e), "min singular > 0.02 at 1/10")
    b, M, s0, s, r, gap = DATA[n]
    s0, s, r, gap = map(F, [s0, s, r, gap])
    rows = [sum(map(abs, row)) for row in K]
    cols = [sum(map(abs, col)) for col in zip(*K)]
    check(2 * max(rows) * max(u + v for u, v in zip(rows, cols)) < (M * T) ** 2, "global bound")
    A = center(K, [2 * int(t) for t in b])
    check(det(A) < 0, "binary sign")
    check_min(A, -((-((s0 * U) ** 2)) // 1))  # ceil((s0 U)^2)
    check(F(".99") * s0 - F(".01") > s, "affine perturbation")
    B = F(".101") * M
    check(B * r * r < s and (1 + B) * r < 2, "chart and no wrap")
    check(s * r - B * r**3 / 3 > gap, "clearance")
    print(n, b, "band [.099,.101] r", float(r), "gap >", float(gap))
    if n == "1024":
        locking(w, K)


if __name__ == "__main__":
    for n in PINS:
        audit(n, sys.argv[1] if len(sys.argv) > 1 else None)
    print("PASS")
