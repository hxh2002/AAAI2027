from fractions import Fraction
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import extract_checkpoint, sha256


def exact(value):
    from flint import arb, fmpq
    q = value if isinstance(value, Fraction) else Fraction(float(value))
    return arb(fmpq(q.numerator, q.denominator))


def factor_arb(field, phi):
    from flint import arb
    m = field.m
    velocity = [exact(field.exact_parameter('omega_cond', i)) for i in range(m)]
    J = [[arb(0) for _ in range(m)] for _ in range(m)]
    for i in range(m):
        for j in range(m):
            if i != j:
                k = exact(field.exact_parameter('K_cond', i, j))
                delta = phi[j] - phi[i]
                velocity[i] += k * delta.sin()
                v = k * delta.cos()
                J[i][j] += v
                J[i][i] -= v
    return velocity, J


def factor_matrix(field, phi, h, solver):
    from flint import arb_mat
    m = field.m
    I = arb_mat([[int(i == j) for j in range(m)] for i in range(m)])
    H = exact(h)
    k1, j1 = factor_arb(field, phi)
    A1 = arb_mat(j1)
    if solver == 'euler': return I + H * A1
    if solver != 'rk4': raise ValueError('unknown solver')
    p2 = [x + H * k / 2 for x, k in zip(phi, k1)]
    k2, j2 = factor_arb(field, p2)
    A2, D2 = arb_mat(j2), I + H * A1 / 2
    p3 = [x + H * k / 2 for x, k in zip(phi, k2)]
    k3, j3 = factor_arb(field, p3)
    A3, D3 = arb_mat(j3), I + H * A2 * D2 / 2
    p4 = [x + H * k for x, k in zip(phi, k3)]
    _, j4 = factor_arb(field, p4)
    A4, D4 = arb_mat(j4), I + H * A3 * D3
    return I + H * (A1 + 2 * A2 * D2 + 2 * A3 * D3 + A4 * D4) / 6


def rational_interval_sign(matrix):
    # Independent exact rational interval elimination on Arb's outward endpoints.
    def endpoints(x):
        return Fraction(str(x.lower().fmpq())), Fraction(str(x.upper().fmpq()))
    def sub(a, b): return a[0] - b[1], a[1] - b[0]
    def mul(a, b):
        vals = [x * y for x in a for y in b]
        return min(vals), max(vals)
    def div(a, b):
        if b[0] <= 0 <= b[1]: raise ZeroDivisionError
        return mul(a, (1 / b[1], 1 / b[0]))
    n = matrix.nrows()
    A = [[endpoints(matrix[i, j]) for j in range(n)] for i in range(n)]
    sign = 1
    for k in range(n):
        pivot = next((i for i in range(k, n) if A[i][k][0] > 0 or A[i][k][1] < 0), None)
        if pivot is None: return 0
        if pivot != k:
            A[pivot], A[k] = A[k], A[pivot]
            sign = -sign
        if A[k][k][1] < 0: sign = -sign
        for i in range(k + 1, n):
            ratio = div(A[i][k], A[k][k])
            for j in range(k + 1, n): A[i][j] = sub(A[i][j], mul(ratio, A[k][j]))
    return sign


def factor_certificate(field, phi, h, solver='euler', bits=160):
    from flint import ctx
    phi = np.asarray(phi, dtype=np.float64)
    if phi.shape != (field.m,) or not np.isfinite(phi).all() or not np.isfinite(h):
        raise ValueError('invalid factor witness or h')
    with ctx.workprec(bits):
        matrix = factor_matrix(field, [exact(x) for x in phi], h, solver)
        det = matrix.det()
        sign = -1 if det < 0 else (1 if det > 0 else 0)
        rational_sign = rational_interval_sign(matrix)
        formal = bool(sign and rational_sign == sign)
        return {'status': 'certified' if formal else 'unresolved', 'sign': sign if formal else 0,
                'arb_sign': sign, 'rational_interval_sign': rational_sign,
                'det_enclosure': str(det), 'arithmetic': f'python-flint Arb {bits} bits plus rational interval LU',
                'semantics': 'exact checkpoint binary values times exact binary64 scales; exact witness and h',
                'solver': solver, 'bits': bits, 'formal_scope': 'autonomous conditioning factor only'}


def bundle_payload(bundle):
    return hashlib.sha256(json.dumps(bundle, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_bundle(path, snapshot, phi, h, solver, certificate):
    bundle = {'checkpoint': snapshot['checkpoint'], 'checkpoint_sha256': snapshot['checkpoint_sha256'],
              'raw_tensor_hashes': snapshot['raw_tensor_hashes'], 'tensor_hashes': snapshot['tensor_hashes'],
              'scales_hex': snapshot['scales_hex'], 'official_model_sha256': snapshot['official_model_sha256'],
              'phi_hex': [float(x).hex() for x in phi], 'h_hex': float(h).hex(), 'solver': solver,
              'certificate': certificate}
    bundle['payload_sha256'] = bundle_payload(bundle)
    Path(path).write_text(json.dumps(bundle, sort_keys=True, indent=2, allow_nan=False))
    return sha256(path)


def replay(path, expected_sha256):
    if sha256(path) != expected_sha256: raise ValueError('certificate bundle file hash mismatch')
    bundle = json.loads(Path(path).read_text())
    payload_hash = bundle.pop('payload_sha256')
    if bundle_payload(bundle) != payload_hash: raise ValueError('certificate payload hash mismatch')
    if sha256(bundle['checkpoint']) != bundle['checkpoint_sha256']: raise ValueError('checkpoint hash mismatch')
    field, snapshot = extract_checkpoint(bundle['checkpoint'])
    for key in ('raw_tensor_hashes', 'tensor_hashes', 'scales_hex', 'official_model_sha256'):
        if snapshot[key] != bundle[key]: raise ValueError(f'{key} mismatch')
    cert = factor_certificate(field, [float.fromhex(x) for x in bundle['phi_hex']],
                              float.fromhex(bundle['h_hex']), bundle['solver'], bundle['certificate']['bits'])
    if cert != bundle['certificate']: raise ValueError('independently recomputed certificate mismatch')
    return {'status': 'verified' if cert['status'] == 'certified' else 'unresolved',
            'bundle_sha256': expected_sha256, 'certificate': cert}


def certify_root(field, witness, candidate, h, radius=1e-7, bits=192):
    from flint import arb, ctx
    from .core import factor_jacobian
    with ctx.workprec(bits):
        m = field.m
        x = [exact(t) for t in candidate]
        X = [t + arb(0, exact(radius)) for t in x]
        p = [exact(t) for t in witness]
        wv, _ = factor_arb(field, p)
        target = [a + exact(h) * b for a, b in zip(p, wv)]
        fx, _ = factor_arb(field, x)
        F = [a + exact(h) * b - y for a, b, y in zip(x, fx, target)]
        J = factor_matrix(field, X, h, 'euler')
        R = np.linalg.inv(np.eye(m) + h * factor_jacobian(field, np.asarray(candidate)))
        Q = [[exact(v) for v in row] for row in R]
        K = []
        for i in range(m):
            center = x[i] - sum((Q[i][j] * F[j] for j in range(m)), arb(0))
            remainder = arb(0)
            for j in range(m):
                a = exact(int(i == j)) - sum((Q[i][k] * J[k, j] for k in range(m)), arb(0))
                remainder += a * (X[j] - x[j])
            K.append(center + remainder)
        inclusion = all(K[i].lower() > X[i].lower() and K[i].upper() < X[i].upper() for i in range(m))
        distinct = any(not ((X[i] - p[i]) / 2).sin().contains(0) for i in range(m))
        return {'status': 'certified_factor_exact_real_collision' if inclusion and distinct else 'unresolved',
                'root_existence_krawczyk_strict_inclusion': bool(inclusion),
                'torus_distinct_by_interval_sine': bool(distinct),
                'box_center_hex': [float(t).hex() for t in candidate], 'radius_hex': float(radius).hex(),
                'boxes': [str(t) for t in X], 'krawczyk_image': [str(t) for t in K],
                'bits': bits, 'full_map_collision': False, 'sampler_reachable': 'not established'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('bundle')
    parser.add_argument('--expected-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.bundle, args.expected_sha256), sort_keys=True))


if __name__ == '__main__': main()
