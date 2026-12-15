"""Complete the all-class Euler threshold for n1024. All decisions are integer.
Run from the experiments directory with python cdgauge_v6/threshold.py. Replays boundary.py
before checking the additional low-step witnesses. No matrix is integrated.
"""
from pathlib import Path
import contextlib
import io
import json
import boundary
from boundary import U, main_blocks, dot
from charts import T, center, load, det, check
import numpy as np


def small():
    C = load("1024")[1]
    rows = []
    for N in range(1, 20):
        for j in range(129):
            code = "02100000" if j == 128 else format(j, "08b").replace("1", "2")
            A = center(C, code)
            for i in range(8):
                A[i][i] += (N - 10) * T
            num = det(A)
            if num < 0:
                rows.append(dict(N=N, quarter_turns=code, numerator=str(num)))
                break
        else:
            raise ArithmeticError(f"no factor witness at {N}")
    return rows


def middle(K, drives):
    i = 652
    # Bound absolute row sums before matvecs, including intermediate partial sums.
    check(int(abs(K).max()) * 1024 + int(abs(drives).max()) * 8 < 2**63, "int64")
    check(dot(K[i], K[i]) * dot(K[:, i], K[:, i]) < 66**2 * U**4, "Schur cross")
    records = []
    for c, D in enumerate(drives):
        s = np.where(K[i] >= 0, 1, -1).astype(np.int64)
        t = np.where(D[i] >= 0, 1, -1).astype(np.int64)
        z = K @ s + D @ t
        for k in range(201):
            m = s * z
            target = int(m[i])
            m[i] = -10000 * U
            j = int(m.argmax())
            if m[j] < 10 * U:
                break
            s[j] *= -1
            z += 2 * s[j] * K[:, j]
        check(np.array_equal(z, K @ s + D @ t), "flip replay")
        check(100 * target > 12036 * U and 100 * int(m[j]) < 998 * U and k <= 197, "diagonals")
        # W > -9 I is certified by boundary.main. The other block has
        # symmetric part > (N-19) I. The Schur correction is < 66/(N-19).
        for N in range(20, 100):
            check((120 - N) * (N - 19) > 66, "Schur interval")
        records.append(dict(label=c, flips=k, target_units=target, other_max_units=int(m[j])))
    return records


def verify(folder):
    with contextlib.redirect_stdout(io.StringIO()) as log:
        boundary.main(folder)
    high = json.loads(log.getvalue())
    check(high["shift9_margin"] > 0 and high["negative_from"] == 100, "bounds")
    check(high["positive_from"] == 219 and high["classes"][7]["end"] == 218, "tail")
    return dict(factor_denominator="(N * 2^96)^8", factor=small(),
                main_denominator=str(U), main=middle(*main_blocks(folder)),
                collision_through=[r["end"] for r in high["classes"]],
                all_classes_iff_N_at_least=219)


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parent / "weights"), indent=2))
