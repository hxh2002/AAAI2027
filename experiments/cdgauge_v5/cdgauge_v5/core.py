from __future__ import annotations

import hashlib
import math
import os
import sys
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np

PARAMETERS = ('omega', 'K', 'omega_cond', 'K_cond', 'K_drive')


@dataclass(frozen=True)
class Field:
    omega: np.ndarray
    K: np.ndarray
    omega_cond: np.ndarray
    K_cond: np.ndarray
    K_drive: np.ndarray
    parameterization: str
    k_scale: float
    kcond_scale: float
    drive_scale: float
    raw_parameters: dict | None = None

    def __post_init__(self):
        for name in PARAMETERS:
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError('nonfinite checkpoint parameter')
        if (self.K.shape != (self.n, self.n) or self.K_cond.shape != (self.m, self.m)
                or self.K_drive.ndim != 3 or self.K_drive.shape[1:] != (self.n, self.m)
                or not self.K_drive.shape[0]):
            raise ValueError('inconsistent field shapes')
        if not all(math.isfinite(x) for x in (self.k_scale, self.kcond_scale, self.drive_scale)):
            raise ValueError('nonfinite scale')

    @property
    def n(self): return self.omega.size
    @property
    def m(self): return self.omega_cond.size
    @property
    def d(self): return self.n + self.m
    @property
    def classes(self): return self.K_drive.shape[0]

    def exact_parameter(self, name, *index):
        array = self.raw_parameters[name] if self.raw_parameters is not None else getattr(self, name)
        value = Fraction(float(array[index]))
        if name in ('K', 'K_cond') and index[-1] == index[-2]:
            return Fraction()
        scale = {'K': self.k_scale, 'K_cond': self.kcond_scale, 'K_drive': self.drive_scale}.get(name, 1.)
        return value * Fraction(scale) if self.raw_parameters is not None else value

    def velocity(self, z, c=0):
        z = np.asarray(z)
        if z.shape != (self.d,) or not 0 <= c < self.classes:
            raise ValueError('state shape or class mismatch')
        dtype = z.dtype
        th, ph = z[:self.n], z[self.n:]
        K, C, G = (a.astype(dtype, copy=False) for a in (self.K, self.K_cond, self.K_drive[c]))
        sm, cm, sc, cc = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
        return np.r_[self.omega.astype(dtype) + cm * (K @ sm) - sm * (K @ cm)
                     + cm * (G @ sc) - sm * (G @ cc),
                     self.omega_cond.astype(dtype) + cc * (C @ sc) - sc * (C @ cc)]


def jacobian(field, z, c=0):
    z = np.asarray(z)
    if z.shape != (field.d,) or not np.issubdtype(z.dtype, np.floating):
        raise ValueError('Jacobian requires a floating complete state')
    n, m, dtype = field.n, field.m, z.dtype
    th, ph = z[:n], z[n:]
    A = field.K.astype(dtype, copy=False) * np.cos(th[None, :] - th[:, None])
    np.fill_diagonal(A, 0)
    D = field.K_drive[c].astype(dtype, copy=False) * np.cos(ph[None, :] - th[:, None])
    A[np.diag_indices(n)] = -A.sum(1) - D.sum(1)
    C = field.K_cond.astype(dtype, copy=False) * np.cos(ph[None, :] - ph[:, None])
    np.fill_diagonal(C, 0)
    C[np.diag_indices(m)] = -C.sum(1)
    J = np.zeros((n + m, n + m), dtype=dtype)
    J[:n, :n], J[:n, n:], J[n:, n:] = A, D, C
    return J


def factor_velocity(field, phi):
    phi = np.asarray(phi)
    K = field.K_cond.astype(phi.dtype, copy=False)
    return field.omega_cond.astype(phi.dtype, copy=False) + np.cos(phi) * (K @ np.sin(phi)) - np.sin(phi) * (K @ np.cos(phi))


def factor_jacobian(field, phi):
    phi = np.asarray(phi)
    A = field.K_cond.astype(phi.dtype, copy=False) * np.cos(phi[None, :] - phi[:, None])
    np.fill_diagonal(A, 0)
    A[np.diag_indices(field.m)] = -A.sum(1)
    return A


def euler_map(field, z, h, c=0): return np.asarray(z) + h * field.velocity(z, c)


def rk4_map(field, z, h, c=0):
    z = np.asarray(z)
    k1 = field.velocity(z, c)
    k2 = field.velocity(z + h * k1 / 2, c)
    k3 = field.velocity(z + h * k2 / 2, c)
    k4 = field.velocity(z + h * k3, c)
    return z + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def rk4_jacobian(field, z, h, c=0):
    I = np.eye(field.d, dtype=np.asarray(z).dtype)
    k1, A1 = field.velocity(z, c), jacobian(field, z, c)
    z2 = z + h * k1 / 2
    A2, D2 = jacobian(field, z2, c), I + h * A1 / 2
    z3 = z + h * field.velocity(z2, c) / 2
    A3, D3 = jacobian(field, z3, c), I + h * A2 @ D2 / 2
    z4 = z + h * field.velocity(z3, c)
    A4, D4 = jacobian(field, z4, c), I + h * A3 @ D3
    return I + h * (A1 + 2 * A2 @ D2 + 2 * A3 @ D3 + A4 @ D4) / 6


def strict_bound(field):
    # Products of two binary64 rationals are integer multiples of 2**-2148.
    denominator = 1 << 2148

    def units(name, index):
        if field.raw_parameters is None:
            value, scale = float(getattr(field, name)[index]), 1.
        else:
            value = float(field.raw_parameters[name][index])
            scale = {'K': field.k_scale, 'K_cond': field.kcond_scale, 'K_drive': field.drive_scale}[name]
        a, b = abs(value).as_integer_ratio()
        c, d = abs(scale).as_integer_ratio()
        return (a * c) << (2148 - (b.bit_length() - 1) - (d.bit_length() - 1))

    def text(x): return str(Fraction(x, denominator)) if x else '0/1'

    def certificate(row, col):
        r, c = max(row, default=0), max(col, default=0)
        product = Fraction(r * c, denominator * denominator)
        with localcontext() as context:
            context.prec = 80
            v = float((Decimal(product.numerator) / Decimal(product.denominator)).sqrt())
        if not math.isfinite(v):
            raise OverflowError('bound cannot be represented by a finite binary64 upper bound')
        while Fraction(v) ** 2 < product:
            v = math.nextafter(v, math.inf)
        h = None if v == 0 else math.nextafter(.5 / v, 0.)
        hv = None if h is None else Fraction(h) * Fraction(v)
        if hv is not None and not hv < 1:
            raise ArithmeticError('Neumann margin must be strictly positive')
        return {'row_sum_exact': [text(x) for x in row], 'col_sum_exact': [text(x) for x in col],
                'row_max_exact': text(r), 'col_max_exact': text(c), 'M_upper': v,
                'M_upper_hex': v.hex(), 'M_square_ge_row_col_product': Fraction(v) ** 2 >= product,
                'h_pos': h, 'hM_exact': None if hv is None else str(hv),
                'strict_margin_exact': None if hv is None else str(1 - hv),
                'certificate_scope': 'Euler no-folding sufficient condition; not autonomous flow embeddability'}

    def coupling(name, size):
        rows, cols = [0] * size, [0] * size
        for i in range(size):
            for j in range(size):
                if i != j:
                    u = units(name, (i, j))
                    rows[i] += u
                    cols[j] += u
        return rows, cols

    main_rows, main_cols = coupling('K', field.n)
    cond_rows, cond_cols = coupling('K_cond', field.m)
    result = {'semantics': 'exact stored binary parameters times exact binary64 effective scales; diagonal removed',
              'cond': certificate([2 * x for x in cond_rows], [x + y for x, y in zip(cond_cols, cond_rows)]),
              'main_internal': certificate([2 * x for x in main_rows], [x + y for x, y in zip(main_cols, main_rows)]),
              'per_class': {}}
    for c in range(field.classes):
        drive_rows, drive_cols = [0] * field.n, [0] * field.m
        for i in range(field.n):
            for j in range(field.m):
                u = units('K_drive', (c, i, j))
                drive_rows[i] += u
                drive_cols[j] += u
        # Block-triangular full Jacobian: main rows depend on main and conditioning,
        # conditioning rows are autonomous.  Row/column sums are bounded entrywise.
        # A main row has: |K| off-diagonal, |diag| <= row|K| + row|G|, and |G| entries.
        main_rows_bound = [2 * main_rows[i] + drive_rows[i] for i in range(field.n)]
        full_rows = [2 * main_rows[i] + 2 * drive_rows[i] for i in range(field.n)] + [2 * x for x in cond_rows]
        main_columns = [main_cols[j] + main_rows[j] + drive_rows[j] for j in range(field.n)]
        cond_columns = [drive_cols[j] + cond_cols[j] + cond_rows[j] for j in range(field.m)]
        main = certificate(main_rows_bound, main_columns)
        drive = certificate(list(drive_rows), list(drive_cols))
        full = certificate(full_rows, main_columns + cond_columns)
        result['per_class'][str(c)] = {'main': main, 'drive': drive, 'cond': result['cond'], 'full': full}
    worst = max(result['per_class'], key=lambda c: result['per_class'][c]['full']['M_upper'])
    result['full'] = dict(result['per_class'][worst]['full'], worst_class_id=int(worst))
    result['factor'] = result['cond']
    result['main'] = result['main_internal']
    return result


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def array_hash(array):
    array = np.ascontiguousarray(array)
    header = f'{array.dtype.str}:{array.shape}:'.encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def load_official(path):
    import torch
    root = Path(os.environ.get('CDGAUGE_OFFICIAL_ROOT', str(Path(__file__).resolve().parents[2]/'cdgauge_v6'))).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'official source root unavailable: {root}')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from un0.model import build_cifar10_model, build_from_config
    raw = torch.load(path, map_location='cpu', weights_only=True)
    config = raw.get('config')
    state = raw.get('model', raw.get('net'))
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError('checkpoint lacks config/model state_dict')
    model = build_from_config(build_cifar10_model, config)
    expected = set(model.state_dict())
    given = set(state)
    convention = 'as_is'
    if given != expected:
        candidates = []
        stripped = {key.replace('_orig_mod.', ''): value for key, value in state.items()}
        candidates.append(('stripped_orig_mod', stripped))
        prefixed = {}
        for key, value in state.items():
            if key.startswith(('dynamics.', 'decoder.', 'readout.')) and '._orig_mod.' not in key:
                prefix, rest = key.split('.', 1)
                key = f'{prefix}._orig_mod.{rest}'
            prefixed[key] = value
        candidates.append(('prefixed_orig_mod', prefixed))
        for name, candidate in candidates:
            if set(candidate) == expected:
                state, convention = candidate, name
                break
        else:
            missing = sorted(expected - given)[:5]
            unexpected = sorted(given - expected)[:5]
            raise ValueError('checkpoint state_dict keys do not match the official model; '
                             f'missing={missing}, unexpected={unexpected}')
    model.load_state_dict(state, strict=True)
    model._cdgauge_key_convention = convention
    return model.eval(), config, root


def extract_checkpoint(path, device='cpu'):
    if device != 'cpu':
        raise ValueError('extraction is CPU-only; no implicit device conversion')
    model, cfg, root = load_official(path)
    d = model.dynamics
    raw = {k: getattr(d, k).detach().cpu().double().numpy().copy() for k in PARAMETERS}
    raw['omega'] = raw['omega'].ravel()
    raw['omega_cond'] = raw['omega_cond'].ravel()
    effective = {k: v.copy() for k, v in raw.items()}
    for name, scale in (('K', d._K_scale), ('K_cond', d._K_cond_scale), ('K_drive', d._K_drive_scale)):
        if name != 'K_drive':
            np.fill_diagonal(effective[name], 0)
        effective[name] *= float(scale)
    field = Field(**effective, parameterization=str(d.parameterization), k_scale=float(d._K_scale),
                  kcond_scale=float(d._K_cond_scale), drive_scale=float(d._K_drive_scale), raw_parameters=raw)
    return field, {'checkpoint': str(Path(path).absolute()), 'checkpoint_realpath': str(Path(path).resolve()),
                   'checkpoint_sha256': sha256(path),
                   'n': field.n, 'n_cond': field.m, 'state_dim': field.d, 'classes': field.classes,
                   'solver': model.solver, 'num_steps': model.num_steps, 'integration_time': model.integration_time,
                   'parameterization': str(d.parameterization), 'config': cfg,
                   'scales_hex': {k: float(v).hex() for k, v in [('K', d._K_scale), ('K_cond', d._K_cond_scale), ('K_drive', d._K_drive_scale)]},
                   'raw_tensor_hashes': {k: array_hash(v) for k, v in raw.items()},
                   'tensor_hashes': {k: array_hash(getattr(field, k)) for k in PARAMETERS},
                   'official_source_root': str(root), 'official_model_sha256': sha256(root / 'un0/model.py'),
                   'state_dict_key_convention': getattr(model, '_cdgauge_key_convention', 'as_is'),
                   'exact_semantics': 'checkpoint binary values times exact stored binary64 scale; numerical field rounds products to binary64'}
