from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import yaml

from .core import (array_hash, euler_map, extract_checkpoint, jacobian, rk4_jacobian,
                   rk4_map, sha256, strict_bound)

BASE = {'experiment', 'checkpoint', 'output_root', 'seed', 'initial_state',
        'allow_synthetic_initial_state', 'samples', 'class_ids', 'history_roots',
        'svd_samples', 'svd_steps', 'witness_index', 'certificate_bits'}
EXPERIMENT_FIELDS = {
    'E0': BASE,
    'E1': BASE,
    'E2': BASE | {'schemes', 'tracks'},
    'E3': BASE | {'steps', 'checkpoints', 'max_candidates', 'full_discovery_candidates'},
    'E4': BASE | {'rtol', 'atol', 'strict_rtol', 'strict_atol', 'quality_features',
                  'quality_features_sha256', 'quality_k'},
    'E5': BASE | {'steps', 'starts', 'max_evaluations', 'canonical_search'},
    'E6': BASE | {'steps'},
    'E7': BASE,
}
REQUIRED_DEPENDENCIES = {
    'E0': ('torch',),
    'E1': (),
    'E2': (),
    'E3': ('python-flint',),
    'E4': ('torch', 'torchdiffeq'),
    'E5': ('python-flint', 'scipy'),
    'E6': ('python-flint',),
    'E7': (),
}


def validate_schemes(schemes):
    if not isinstance(schemes, list) or not schemes:
        raise ValueError('schemes must be a nonempty list')
    result, identifiers = [], set()
    for index, scheme in enumerate(schemes):
        if not isinstance(scheme, dict) or set(scheme) != {'id', 'solver', 'num_steps', 'total_time'}:
            raise ValueError(f'scheme {index} must contain exactly id, solver, num_steps, total_time')
        identifier = scheme['id']
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError('scheme ids must be unique nonempty strings')
        identifiers.add(identifier)
        solver = scheme['solver']
        if solver not in ('euler', 'rk4'):
            raise ValueError(f'unsupported solver in scheme {identifier}: {solver}')
        num_steps = scheme['num_steps']
        total_time = scheme['total_time']
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
            raise ValueError(f'scheme {identifier} num_steps must be a positive integer')
        if (not isinstance(total_time, (int, float)) or isinstance(total_time, bool)
                or not np.isfinite(total_time) or total_time <= 0):
            raise ValueError(f'scheme {identifier} total_time must be finite and positive')
        result.append({'id': identifier, 'solver': solver, 'num_steps': num_steps,
                       'total_time': float(total_time), 'h': float(total_time) / num_steps})
    return result


def digest(path): return sha256(path)


def atomic_json(path, value):
    tmp = Path(path).with_name(Path(path).name + '.tmp-' + uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True))
    os.replace(tmp, path)


def resolve_config_path(base, value):
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return os.path.abspath(path)


def load_states(cfg, dimension, classes):
    source = cfg['initial_state']
    if source == 'generated':
        if not cfg['allow_synthetic_initial_state']:
            raise ValueError('generated initial states require allow_synthetic_initial_state: true')
        rng = np.random.default_rng(int(cfg['seed']))
        bank = {c: rng.uniform(-np.pi, np.pi, (int(cfg['samples']), dimension)) for c in classes}
        source_kind = 'synthetic_generated_not_historical'
    else:
        path = Path(source)
        if path.is_dir():
            manifest_path = path / 'manifest.json'
            if manifest_path.is_file() or (path / 'parameters.json').is_file():
                from .official_states import KIND, validate_bundle
                provenance = json.loads(manifest_path.read_text())
                if (path / 'parameters.json').is_file() or (isinstance(provenance, dict) and 'type' in provenance):
                    if not isinstance(provenance, dict) or provenance.get('type') != KIND:
                        raise ValueError('unknown initial state manifest type')
                    bank = validate_bundle(path, cfg['checkpoint'], dimension, classes,
                                           int(cfg['samples']), int(cfg['seed']))
                    return {c: states.astype(np.float64) for c, states in bank.items()}, KIND
            bank = {}
            for c in classes:
                state_path = path / f'states_class{c:02d}.npy'
                if not state_path.is_file():
                    raise FileNotFoundError(f'missing class-{c} historical state bank: {state_path}')
                bank[c] = np.load(state_path, allow_pickle=False)
            source_kind = 'historical_class_stratified_bank'
        elif path.is_file():
            loaded = np.load(path, allow_pickle=False)
            if loaded.ndim == 3 and loaded.shape[0] == len(classes):
                bank = {c: loaded[i] for i, c in enumerate(classes)}
                source_kind = 'historical_class_stratified_file'
            else:
                bank = {c: loaded for c in classes}
                source_kind = 'historical_shared_state_file'
        else:
            raise FileNotFoundError(f'historical initial_state source does not exist: {path}')
    used_time_index = False
    for c, states in bank.items():
        if states.ndim == 3 and states.shape[-1] == dimension:
            states = states[:, 0, :]
            used_time_index = True
        if states.ndim != 2 or states.shape[1] != dimension or states.shape[0] < int(cfg['samples']):
            raise ValueError(f'class-{c} initial states must provide at least {(int(cfg["samples"]), dimension)}, got {states.shape}')
        states = np.asarray(states[:int(cfg['samples'])], dtype=np.float64)
        if not np.isfinite(states).all():
            raise ValueError(f'class-{c} initial states contain nonfinite values')
        bank[c] = states
    if used_time_index:
        source_kind += '+first_time_index_zero'
    return bank, source_kind


def environment():
    import torch
    names = ('numpy', 'PyYAML', 'torch', 'torchdiffeq', 'scipy', 'mpmath', 'python-flint')
    versions = {}
    for name in names:
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    return {'python': sys.executable, 'python_version': sys.version, 'platform': platform.platform(),
            'dependencies': versions, 'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def validate_history_roots(cfg):
    """Index historical artifacts without treating any stored value as expected.

    Every reported number is read from a referenced file and accompanied by that
    file's sha256.  A missing artifact is recorded as missing; nothing is
    regenerated or silently substituted.
    """
    found = []
    for root in cfg['history_roots']:
        path = Path(root).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f'history audit root does not exist: {path}')
        sources = []
        for p in sorted(path.rglob('*')):
            if not p.is_file() or p.suffix not in ('.json', '.parquet', '.yaml', '.npy'):
                continue
            if p.name in ('attribution_census.json', 'attribution_witnesses.json', 'boundary_scan.json',
                          'candidates.parquet', 'manifest.json', 'config.yaml'):
                item = {'path': str(p), 'sha256': digest(p)}
                if p.name == 'attribution_census.json':
                    value = json.loads(p.read_text())
                    counts = value.get('counts', {})
                    total = value.get('total_negative_candidates')
                    numeric = [v for v in counts.values() if isinstance(v, int)]
                    item.update(kind='historical_ledger_attribution',
                                total_negative_candidates=total,
                                counts=counts,
                                unresolved=value.get('unresolved'),
                                scope=value.get('scope'),
                                counts_sum=sum(numeric) if numeric else None,
                                counts_consistent=(sum(numeric) == total) if numeric and isinstance(total, int) else None,
                                observed_only=True)
                elif p.name == 'boundary_scan.json':
                    value = json.loads(p.read_text())
                    table = value.get('scheme_negative_rate_table') or []
                    item.update(kind='historical_reintegration_scan',
                                schemes=table,
                                scheme_count=len(table),
                                negative_total=sum(int(row.get('negative', 0)) for row in table),
                                total_steps=sum(int(row.get('total', 0)) for row in table),
                                descriptive_only=value.get('descriptive_only'),
                                initial_state_provenance=value.get('z0_states_archive'),
                                field_meta=value.get('field_meta'),
                                anchor_check=value.get('anchor_check'),
                                h_star_interval=value.get('h_star_interval'),
                                observed_only=True)
                elif p.name == 'candidates.parquet':
                    import pandas as pd
                    table = pd.read_parquet(p)
                    item.update(kind='historical_candidate_ledger', rows=len(table),
                                full_negative=int((table['sign_full'] < 0).sum()),
                                checkpoint_hashes=sorted(table['checkpoint_sha256'].unique().tolist()),
                                state_dtype=sorted(table['state_dtype'].unique().tolist()),
                                observed_only=True)
                sources.append(item)
        found.append({'path': str(path), 'evidence_sources': sources,
                      'status': 'evidence_found' if sources else 'missing_recognized_history_artifacts'})
    return found


def scan(field, states_by_class, classes, schemes, tracks, svd_samples, svd_steps):
    """Two-track scan.

    A_fixed_state evaluates one step of the requested scheme at the same frozen
    states for every scheme.  B_reintegrated_trajectory integrates each scheme
    from the same initial states for exactly its own num_steps, so total time is
    matched while the visited states are allowed to differ.
    """
    records, negative_states = [], []
    for c in classes:
        for scheme in schemes:
            h, solver, num_steps = scheme['h'], scheme['solver'], scheme['num_steps']
            for track in tracks:
                path_states = states_by_class[c].copy()
                step_count = 1 if track == 'A_fixed_state' else num_steps
                for k in range(step_count):
                    for i, z in enumerate(path_states):
                        dtype = z.dtype
                        J = (np.eye(field.d, dtype=dtype) + h * jacobian(field, z, c)
                             if solver == 'euler' else rk4_jacobian(field, z, h, c))
                        sign, logdet = np.linalg.slogdet(J)
                        factor_sign, factor_logdet = np.linalg.slogdet(J[field.n:, field.n:])
                        finite = bool(np.isfinite(z).all() and np.isfinite(J).all() and np.isfinite(logdet))
                        if not finite:
                            sign, logdet = 0, None
                        record = {'class_id': c, 'sample_id': i, 'trajectory_step': k,
                                  'scheme_id': scheme['id'], 'h': h, 'num_steps': num_steps,
                                  'total_time': scheme['total_time'], 'solver': solver, 'track': track,
                                  'state_sha256': hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest(),
                                  'dtype': str(dtype), 'sign': int(sign), 'logabsdet': logdet,
                                  'factor_sign': int(factor_sign),
                                  'factor_logabsdet': float(factor_logdet) if np.isfinite(factor_logdet) else None,
                                  'zero': bool(sign == 0), 'nonfinite': not finite, 'unresolved': False}
                        if i < svd_samples and k in svd_steps:
                            factor_singular = np.linalg.svd(J[field.n:, field.n:], compute_uv=False)
                            record['svd_subset'] = {'block': 'conditioning_factor',
                                                    'min_singular': float(factor_singular[-1]),
                                                    'condition': float(factor_singular[0] / factor_singular[-1]) if factor_singular[-1] else None}
                            if field.d <= 128:
                                singular = np.linalg.svd(J, compute_uv=False)
                                record['svd_subset']['full_min_singular'] = float(singular[-1])
                                record['svd_subset']['full_condition'] = float(singular[0] / singular[-1]) if singular[-1] else None
                        if sign < 0:
                            negative_states.append({'record_index': len(records), 'state': np.array(z, copy=True)})
                        records.append(record)
                    if track == 'B_reintegrated_trajectory':
                        step = euler_map if solver == 'euler' else rk4_map
                        path_states = np.stack([step(field, z, h, c) for z in path_states])
    return records, negative_states


def summarise_scan(records, tracks):
    summary = {}
    for track in tracks:
        selected = [row for row in records if row['track'] == track]
        summary[track] = {
            'records': len(selected),
            'negative': sum(row['sign'] < 0 for row in selected),
            'negative_factor': sum(row['factor_sign'] < 0 for row in selected),
            'zero': sum(row['zero'] for row in selected),
            'nonfinite': sum(row['nonfinite'] for row in selected),
        }
    return summary


def trajectory_summaries(records):
    grouped = {}
    for row in records:
        if row['track'] != 'B_reintegrated_trajectory':
            continue
        key = (row['class_id'], row['scheme_id'], row['sample_id'])
        entry = grouped.setdefault(key, {'class_id': row['class_id'], 'scheme_id': row['scheme_id'],
                                         'sample_id': row['sample_id'], 'steps': 0, 'negative_steps': 0,
                                         'any_negative': False, 'any_nonfinite': False})
        entry['steps'] += 1
        entry['negative_steps'] += int(row['sign'] < 0)
        entry['any_negative'] = entry['any_negative'] or row['sign'] < 0
        entry['any_nonfinite'] = entry['any_nonfinite'] or row['nonfinite']
    return [grouped[key] for key in sorted(grouped)]


def run(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict) or cfg.get('experiment') not in EXPERIMENT_FIELDS:
        raise ValueError('configuration must name E0-E7')
    required = EXPERIMENT_FIELDS[cfg['experiment']]
    if cfg['experiment'] == 'E5' and set(cfg) == required - {'canonical_search'}:
        # Preserve pre-canonical E5 configurations without rewriting them.
        cfg = dict(cfg)
        cfg['canonical_search'] = False
    elif set(cfg) != required:
        raise ValueError(f"{cfg['experiment']} requires exactly {sorted(required)}; received {sorted(cfg)}")
    cfg = dict(cfg)
    cfg['checkpoint'] = resolve_config_path(path.parent, cfg['checkpoint'])
    if 'checkpoints' in cfg: cfg['checkpoints'] = [resolve_config_path(path.parent, p) for p in cfg['checkpoints']]
    if cfg.get('quality_features') is not None:
        cfg['quality_features'] = resolve_config_path(path.parent, cfg['quality_features'])
    elif cfg.get('quality_features_sha256') is not None:
        raise ValueError('quality_features_sha256 requires quality_features')
    cfg['output_root'] = resolve_config_path(path.parent, cfg['output_root'])
    if cfg['initial_state'] != 'generated': cfg['initial_state'] = resolve_config_path(path.parent, cfg['initial_state'])
    cfg['history_roots'] = [resolve_config_path(path.parent, x) for x in cfg['history_roots']]
    if cfg['experiment'] == 'E7':
        raise ValueError('E7 not implemented: independent architecture adapter and checkpoint are required')
    env = environment()
    missing = [name for name in REQUIRED_DEPENDENCIES[cfg['experiment']]
               if env['dependencies'].get(name) is None]
    if missing:
        raise RuntimeError(f"{cfg['experiment']} requires missing dependencies: {missing}")
    if cfg['experiment'] == 'E2':
        cfg['schemes'] = validate_schemes(cfg['schemes'])
        if cfg['tracks'] == ['A_fixed_state']:
            if any(scheme['num_steps'] != 1 for scheme in cfg['schemes']):
                raise ValueError('E2 A-only scans require explicit one-step schemes')
        elif len(cfg['tracks']) != 2 or set(cfg['tracks']) != {'A_fixed_state', 'B_reintegrated_trajectory'}:
            raise ValueError('E2 requires both tracks, or A_fixed_state alone for one-step probes')
    root = Path(cfg['output_root']); root.mkdir(parents=True, exist_ok=True)
    rid = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + uuid.uuid4().hex[:12]
    out = root / rid; out.mkdir()
    manifest = {'run_id': rid, 'status': 'running', 'config': str(path), 'config_sha256': digest(path),
                'code_sha256': {str(p.relative_to(Path(__file__).parents[1])): digest(p)
                                for p in Path(__file__).parents[1].rglob('*.py')},
                'experiment': cfg['experiment'], 'started_unix': time.time(), **env}
    atomic_json(out / 'manifest.json', manifest)
    try:
        field, snapshot = extract_checkpoint(cfg['checkpoint'])
        history = validate_history_roots(cfg)
        classes = [int(c) for c in cfg['class_ids']]
        if classes != list(range(field.classes)):
            raise ValueError(f'class_ids must explicitly cover every checkpoint class: {list(range(field.classes))}')
        states, state_kind = load_states(cfg, field.d, classes)
        if cfg['experiment'] == 'E3':
            if not cfg['checkpoints'] or any(not Path(p).is_file() for p in cfg['checkpoints']):
                raise FileNotFoundError('E3 requires every explicitly listed checkpoint file')
            if len(set(cfg['checkpoints'])) != len(cfg['checkpoints']): raise ValueError('duplicate E3 checkpoint paths')
            snapshots = []
            for checkpoint in cfg['checkpoints']:
                extra_field, extra_snapshot = extract_checkpoint(checkpoint)
                if extra_snapshot['checkpoint_sha256'] == snapshot['checkpoint_sha256']:
                    raise ValueError('E3 checkpoint list must contain an additional checkpoint, not only the base checkpoint')
                if extra_field.classes != field.classes:
                    raise ValueError('E3 checkpoint class count must match the explicit class configuration')
                extra_bound = strict_bound(extra_field)
                snapshots.append({'field': extra_field, 'snapshot': extra_snapshot, 'bounds': extra_bound})
        classes = [int(c) for c in cfg['class_ids']]
        if classes != list(range(field.classes)):
            raise ValueError(f'class_ids must explicitly cover every checkpoint class: {list(range(field.classes))}')
        if any(c < 0 or c >= field.classes for c in classes): raise ValueError('class id out of range')
        state_hashes = {str(c): {'array_sha256': hashlib.sha256(np.ascontiguousarray(bank).tobytes()).hexdigest(),
                                 'dtype': str(bank.dtype), 'shape': list(bank.shape),
                                 'source_sha256': digest(Path(cfg['initial_state']) / f'states_class{c:02d}.npy')
                                  if cfg['initial_state'] != 'generated' and Path(cfg['initial_state']).is_dir()
                                  else digest(cfg['initial_state']) if cfg['initial_state'] != 'generated'
                                  and Path(cfg['initial_state']).is_file() else None}
                        for c, bank in states.items()}
        result = {'experiment': cfg['experiment'], 'checkpoint': snapshot,
                  'initial_state_source': cfg['initial_state'], 'initial_state_kind': state_kind,
                  'initial_state_sha256_by_class': state_hashes,
                  'history_audit': history, 'classes': classes}
        if cfg['experiment'] == 'E0':
            from .core import load_official
            model, _, official_root = load_official(cfg['checkpoint'])
            import torch
            parity = {}
            with torch.no_grad():
                for c in classes:
                    z = states[c][0]
                    drive = model.dynamics.K_drive[c:c + 1]
                    official_state = torch.as_tensor(z[None, :], dtype=next(model.parameters()).dtype)
                    official = model.dynamics(official_state, torch.zeros((), dtype=next(model.parameters()).dtype), drive)[0].double().numpy()
                    same_state = official_state[0].double().numpy()
                    ours = field.velocity(same_state, c)
                    parity[str(c)] = {'max_abs_error': float(np.max(np.abs(official - ours))),
                                      'passed': bool(np.allclose(official, ours, rtol=2e-5, atol=2e-5)),
                                      'comparison_dtype': str(next(model.parameters()).dtype),
                                      'state_sha256': hashlib.sha256(z.tobytes()).hexdigest()}
                    if not parity[str(c)]['passed']: raise AssertionError(f'official field parity failed class {c}')
            result['audit'] = {'status': 'completed', 'official_source_root': str(official_root),
                               'official_forward_parity': parity, 'source_paths_checked': history,
                               'claim_boundary': 'historical values are copied only from the referenced files and '
                                                 'are never used as expected values or recreated here; missing '
                                                 'artifacts remain missing'}
        elif cfg['experiment'] in ('E1', 'E3'):
            result['bounds'] = strict_bound(field)
            if cfg['experiment'] == 'E1':
                h_positive = result['bounds']['full']['h_pos']
                rows = []
                for c in classes:
                    for i, z in enumerate(states[c]):
                        J = np.eye(field.d) + float(h_positive) * jacobian(field, z, c)
                        sign, logdet = np.linalg.slogdet(J)
                        rows.append({'class_id': c, 'sample_id': i, 'sign': int(sign),
                                     'logabsdet': float(logdet) if np.isfinite(logdet) else None,
                                     'state_sha256': hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()})
                negative = sum(row['sign'] < 0 for row in rows)
                zero = sum(row['sign'] == 0 for row in rows)
                result['positive_control'] = {
                    'h_pos': h_positive, 'samples': len(rows), 'negative': negative, 'zero': zero,
                    'all_positive': negative == 0 and zero == 0,
                    'scope': 'Euler one-step diffeomorphism check under the strict Neumann margin; '
                             'not an autonomous-flow embeddability certificate',
                    'rows': rows}
                if negative or zero:
                    raise AssertionError('positive-control step produced a non-positive determinant; '
                                         'the global bound or the step-size arithmetic is inconsistent')
            if cfg['experiment'] == 'E3':
                from .certify import factor_certificate, write_bundle
                audits = [{'field': field, 'snapshot': snapshot}] + snapshots
                sweep_results = []
                cert_dir = out / 'certificates'
                cert_dir.mkdir(exist_ok=True)
                for audit in audits:
                    audit_field, audit_snapshot = audit['field'], audit['snapshot']
                    if audit_snapshot['solver'] != 'euler':
                        raise ValueError('E3 candidate scan supports only Euler checkpoints; refusing to '
                                         f"evaluate {audit_snapshot['solver']} with an Euler formula")
                    audit_states, _ = load_states(cfg, audit_field.d, classes)
                    hits = []
                    for c in classes:
                        for h in cfg['steps']:
                            tested = 0
                            for z in audit_states[c][:int(cfg['max_candidates'])]:
                                tested += 1
                                phi = z[audit_field.n:]
                                matrix = np.eye(audit_field.m) + float(h) * __import__(
                                    'cdgauge_v5.core', fromlist=['factor_jacobian']).factor_jacobian(audit_field, phi)
                                sign, logabs = np.linalg.slogdet(matrix)
                                if sign < 0:
                                    cert = factor_certificate(audit_field, phi, float(h), 'euler', int(cfg['certificate_bits']))
                                    state_hash = hashlib.sha256(z.tobytes()).hexdigest()
                                    bundle_path = cert_dir / (
                                        f"{audit_snapshot['checkpoint_sha256']}-class{c:02d}-"
                                        f"h{float(h).hex()}-{state_hash}.json")
                                    bundle_hash = write_bundle(bundle_path, audit_snapshot, phi, float(h), 'euler', cert)
                                    hits.append({'class_id': c, 'h': float(h), 'sample_id': tested - 1,
                                                 'candidates_tested': tested,
                                                 'state_sha256': state_hash,
                                                 'certificate_bundle': str(bundle_path),
                                                 'certificate_bundle_sha256': bundle_hash,
                                                 'discovery_sign': int(sign), 'discovery_logabsdet': float(logabs),
                                                 'certificate': cert})
                                    break
                            else:
                                hits.append({'class_id': c, 'h': float(h), 'candidates_tested': tested,
                                             'status': 'finite_search_found_no_negative_factor_candidate'})
                    certified_factor = any('certificate' in hit and hit['certificate'].get('status') == 'certified'
                                           for hit in hits)
                    full_discovery = []
                    if not certified_factor:
                        discovery_limit = min(int(cfg['max_candidates']), int(cfg['full_discovery_candidates']))
                        for c in classes:
                            for h in cfg['steps'][:1]:
                                for sample_id, z in enumerate(audit_states[c][:discovery_limit]):
                                    J = np.eye(audit_field.d) + float(h) * jacobian(audit_field, z, c)
                                    sign_factor, log_factor = np.linalg.slogdet(J[audit_field.n:, audit_field.n:])
                                    sign_main, log_main = np.linalg.slogdet(J[:audit_field.n, :audit_field.n])
                                    sign_full, log_full = np.linalg.slogdet(J)
                                    full_discovery.append({
                                        'class_id': c, 'h': float(h), 'sample_id': sample_id,
                                        'state_sha256': hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest(),
                                        'sign_factor': int(sign_factor), 'sign_main': int(sign_main),
                                        'sign_full': int(sign_full),
                                        'logabsdet_factor': float(log_factor) if np.isfinite(log_factor) else None,
                                        'logabsdet_main': float(log_main) if np.isfinite(log_main) else None,
                                        'logabsdet_full': float(log_full) if np.isfinite(log_full) else None,
                                        'evidence_level': 'descriptive_float64_no_certificate',
                                        'certificate': None})
                    sweep_results.append({'checkpoint': audit_snapshot, 'bounds': audit['bounds'] if 'bounds' in audit else strict_bound(audit_field),
                                          'structure': {'cond_autonomous': True, 'class_conditional_drive_only': True,
                                                        'class_count': audit_field.classes, 'state_dim': audit_field.d,
                                                        'factory_solver': audit_snapshot['solver'],
                                                        'factory_num_steps': audit_snapshot['num_steps'],
                                                        'factory_h': audit_snapshot['integration_time'] / audit_snapshot['num_steps']},
                                          'candidate_selection': 'first discovered negative factor sign in sample order; fixed before certification',
                                          'max_candidates_per_class_per_h': int(cfg['max_candidates']), 'results': hits,
                                          'full_discovery_triggered': not certified_factor,
                                          'full_discovery': full_discovery,
                                          'full_discovery_scope': 'descriptive float64 block signs; not certificates; '
                                                                  'no negative sign does not prove absence'})
                result['checkpoint_audits'] = sweep_results
            result['audit_scope'] = {'all_classes': classes, 'state_dim': field.d,
                                     'not_default_n1024': cfg['experiment'] == 'E3'}
        elif cfg['experiment'] == 'E2':
            records, negative_states = scan(field, states, classes, cfg['schemes'], cfg['tracks'],
                                            int(cfg['svd_samples']), cfg['svd_steps'])
            result['scan'] = records
            result['schemes'] = cfg['schemes']
            result['track_summary'] = summarise_scan(records, cfg['tracks'])
            result['trajectory_summary'] = trajectory_summaries(records)
            from .certify import factor_certificate, write_bundle
            cert_dir = out / 'certificates'
            cert_dir.mkdir(exist_ok=True)
            selected = {}
            for item in negative_states:
                row = records[item['record_index']]
                if row['factor_sign'] >= 0:
                    continue
                key = (row['class_id'], row['scheme_id'], row['track'])
                score = abs(row['factor_logabsdet']) if row['factor_logabsdet'] is not None else float('inf')
                if key not in selected or score > selected[key][0]:
                    selected[key] = (score, item, row)
            representative = []
            for key in sorted(selected):
                score, item, row = selected[key]
                certificate = factor_certificate(field, item['state'][field.n:], row['h'],
                                                 row['solver'], int(cfg['certificate_bits']))
                bundle_path = cert_dir / f"{row['scheme_id']}-{row['track']}-class{row['class_id']:02d}.json"
                bundle_hash = write_bundle(bundle_path, snapshot, item['state'][field.n:],
                                           row['h'], row['solver'], certificate)
                representative.append({'class_id': row['class_id'], 'scheme_id': row['scheme_id'],
                                       'certificate_bundle': str(bundle_path),
                                       'certificate_bundle_sha256': bundle_hash,
                                       'track': row['track'], 'h': row['h'], 'solver': row['solver'],
                                       'trajectory_step': row['trajectory_step'],
                                       'state_sha256': row['state_sha256'],
                                       'discovery_full_sign': row['sign'],
                                       'discovery_full_logabsdet': row['logabsdet'],
                                       'discovery_factor_sign': row['factor_sign'],
                                       'discovery_factor_logabsdet': row['factor_logabsdet'],
                                       'certificate': certificate,
                                       'scope': 'conditioning factor only; full-map sign remains descriptive'})
            result['representative_certificates'] = representative
            result['certificate_selection'] = ('per (class, scheme, track): record with negative conditioning-factor '
                                               'determinant and the largest absolute factor log-determinant; '
                                               'rule fixed before certification')
            result['scan_semantics'] = {
                'A_fixed_state': 'one step of each scheme evaluated at the identical frozen states',
                'B_reintegrated_trajectory': 'each scheme integrates its own num_steps from the identical initial states',
                'pooling_rule': 'A and B are never pooled into a single prevalence',
                'evidence_level': 'descriptive float64 determinant signs; not formal certificates',
                'global_claim': 'absence of a negative sign in this finite scan is not a global no-folding proof',
            }
        elif cfg['experiment'] == 'E6':
            if len(cfg['steps']) != 1: raise ValueError('E6 requires exactly one stress-test h')
            h = float(cfg['steps'][0]); rows = []
            from .certify import factor_certificate, write_bundle
            cert_dir = out / 'certificates'; cert_dir.mkdir(exist_ok=True)
            for c in classes:
                for z in states[c]:
                    J64 = np.eye(field.d, dtype=np.float64) + h * jacobian(field, z, c)
                    J32 = np.eye(field.d, dtype=np.float32) + np.float32(h) * jacobian(field, z.astype(np.float32), c)
                    s64, l64 = np.linalg.slogdet(J64); s32, l32 = np.linalg.slogdet(J32)
                    checker = factor_certificate(field, z[field.n:], h, 'euler', int(cfg['certificate_bits']))
                    state_hash = hashlib.sha256(z.tobytes()).hexdigest()
                    bundle_path = cert_dir / f'class{c:02d}-{state_hash[:12]}.json'
                    bundle_hash = write_bundle(bundle_path, snapshot, z[field.n:], h, 'euler', checker)
                    factor64 = np.linalg.svd(J64[field.n:, field.n:], compute_uv=False)
                    factor32 = np.linalg.svd(J32[field.n:, field.n:], compute_uv=False)
                    full64 = np.linalg.svd(J64, compute_uv=False)
                    rows.append({'class_id': c, 'state_sha256': state_hash,
                                 'certificate_bundle': str(bundle_path), 'certificate_bundle_sha256': bundle_hash,
                                 'fp64': {'sign': int(s64), 'logabsdet': float(l64)},
                                 'fp32': {'sign': int(s32), 'logabsdet': float(l32)},
                                 'factor_svd_fp64': {'min_singular': float(factor64[-1]),
                                                     'condition': float(factor64[0] / factor64[-1]) if factor64[-1] else None},
                                 'factor_svd_fp32': {'min_singular': float(factor32[-1]),
                                                     'condition': float(factor32[0] / factor32[-1]) if factor32[-1] else None},
                                 'full_svd_fp64': {'min_singular': float(full64[-1]),
                                                   'condition': float(full64[0] / full64[-1]) if full64[-1] else None},
                                 'factor_strict_checker': checker,
                                 'full_strict_checker': 'not available; full sign is diagnostic only'})
            disagreements = [{'class_id': row['class_id'], 'state_sha256': row['state_sha256'],
                              'fp32_sign': row['fp32']['sign'], 'fp64_sign': row['fp64']['sign']}
                             for row in rows if row['fp32']['sign'] != row['fp64']['sign']]
            factor_conditions = [row['factor_svd_fp64']['condition'] for row in rows
                                 if row['factor_svd_fp64']['condition'] is not None]
            full_conditions = [row['full_svd_fp64']['condition'] for row in rows
                               if row['full_svd_fp64']['condition'] is not None]
            result['precision_diagnostic'] = {
                'status': 'completed_diagnostic', 'rows': rows, 'formal_claim': False,
                'limitation': 'full-map strict sign checker is not available; full signs are float diagnostics',
                'summary': {'rows': len(rows), 'fp32_fp64_sign_disagreements': len(disagreements),
                            'disagreements': disagreements,
                            'factor_condition_min': min(factor_conditions) if factor_conditions else None,
                            'factor_condition_max': max(factor_conditions) if factor_conditions else None,
                            'full_condition_min': min(full_conditions) if full_conditions else None,
                            'full_condition_max': max(full_conditions) if full_conditions else None}}
        elif cfg['experiment'] == 'E5':
            from scipy.optimize import root
            from .certify import certify_root
            from .core import factor_velocity
            if len(cfg['steps']) != 1 or not 0 <= int(cfg['witness_index']) < int(cfg['samples']):
                raise ValueError('E5 requires one h and a valid witness_index')
            h = float(cfg['steps'][0]); rng = np.random.default_rng(int(cfg['seed'])); outcomes = []
            for c in classes:
                witness = states[c][int(cfg['witness_index']), field.n:]
                target = witness + h * factor_velocity(field, witness)
                for start_id in range(int(cfg['starts'])):
                    x0 = rng.uniform(-np.pi, np.pi, field.m)
                    sol = root(lambda x: x + h * factor_velocity(field, x) - target, x0,
                               options={'maxfev': int(cfg['max_evaluations'])})
                    residual = float(np.linalg.norm(sol.fun, np.inf))
                    delta = sol.x - witness
                    torus_distance = float(np.linalg.norm(np.angle(np.exp(1j * delta))))
                    distinct = torus_distance > 1e-7
                    row = {'class_id': c, 'start_id': start_id, 'success': bool(sol.success),
                           'candidate': sol.x.tolist(), 'residual_inf': residual,
                           'euclidean_distance': float(np.linalg.norm(delta)), 'torus_distance': torus_distance,
                           'candidate_real_unwrapped': True, 'distinct_on_torus': distinct,
                           'certified': False, 'evidence_level': 'numerical_candidate'}
                    if residual <= 1e-8 and distinct:
                        cert = certify_root(field, witness, sol.x, h)
                        row['root_certificate'] = cert
                        row['certified'] = cert['status'] == 'certified_factor_exact_real_collision'
                        row['evidence_level'] = cert['status']
                    outcomes.append(row)
            certified, seen_candidates = [], set()
            for row in outcomes:
                if not row['certified']:
                    continue
                key = (int(row['class_id']), tuple(np.round(np.asarray(row['candidate']), 12).tolist()))
                if key not in seen_candidates:
                    seen_candidates.add(key)
                    certified.append(row)
            propagation = []
            fullmap_probe = {'status': 'no_certified_factor_collision', 'attempts': [],
                             'full_map_numerical_collision': False,
                             'full_map_collision': False,
                             'interval_certified': False,
                             'sampler_reachable': False}
            if certified:
                import torch
                from .core import euler_map, load_official
                model, _, _ = load_official(cfg['checkpoint'])
                param = next(model.parameters())

                def decode(state):
                    phases = torch.as_tensor(state[None, :field.n], dtype=param.dtype)
                    with torch.no_grad():
                        return model.decoder(model.readout(phases)).double().numpy()

                for row in certified[:3]:
                    c = int(row['class_id'])
                    base = np.array(states[c][int(cfg['witness_index'])], copy=True)
                    phi_other = np.asarray(row['candidate'])
                    target = euler_map(field, base, h, c)
                    theta = base[:field.n].copy()
                    phi_witness = base[field.n:].copy()
                    residual_inf = float('inf')
                    iterations = 0
                    failed_at = None
                    # Homotopy in the conditioning coordinate from the witness to the
                    # factor-collision partner, with damped Newton on the main block.
                    for fraction in np.linspace(0.0, 1.0, 33)[1:]:
                        phi_t = (1.0 - fraction) * phi_witness + fraction * phi_other
                        for _ in range(10):
                            trial = np.r_[theta, phi_t]
                            residual = euler_map(field, trial, h, c)[:field.n] - target[:field.n]
                            residual_inf = float(np.linalg.norm(residual, np.inf))
                            iterations += 1
                            if residual_inf < 1e-11:
                                break
                            main_jacobian = np.eye(field.n) + h * jacobian(field, trial, c)[:field.n, :field.n]
                            try:
                                step = np.linalg.solve(main_jacobian, residual)
                            except np.linalg.LinAlgError:
                                failed_at = float(fraction)
                                break
                            step_norm = float(np.linalg.norm(step))
                            if step_norm > 0.5:
                                step = step * (0.5 / step_norm)
                            accepted = False
                            scale = 1.0
                            for _ in range(14):
                                candidate_theta = theta - scale * step
                                candidate_residual = float(np.linalg.norm(
                                    euler_map(field, np.r_[candidate_theta, phi_t], h, c)[:field.n]
                                    - target[:field.n], np.inf))
                                if candidate_residual < residual_inf:
                                    theta = candidate_theta
                                    residual_inf = candidate_residual
                                    accepted = True
                                    break
                                scale *= 0.5
                            if not accepted:
                                failed_at = float(fraction)
                                break
                        if failed_at is not None or residual_inf < 1e-11:
                            break
                    theta_delta = np.angle(np.exp(1j * (theta - base[:field.n])))
                    full_candidate = bool(residual_inf < 1e-10 and np.linalg.norm(theta_delta) > 1e-7)
                    other = np.r_[theta, phi_other] if full_candidate else np.r_[base[:field.n], phi_other]
                    for steps in (1, 10):
                        za, zb = base.copy(), other.copy()
                        for _ in range(steps):
                            za = euler_map(field, za, h, c)
                            zb = euler_map(field, zb, h, c)
                        main_delta = za[:field.n] - zb[:field.n]
                        cond_delta = za[field.n:] - zb[field.n:]
                        image_a, image_b = decode(za), decode(zb)
                        mse = float(np.mean((image_a - image_b) ** 2))
                        propagation.append({
                            'class_id': c, 'witness_index': int(cfg['witness_index']),
                            'steps': steps, 'h': h, 'solver': 'euler_fp64_field',
                            'initial_main_identical': bool(not full_candidate),
                            'initial_main_torus_distance': float(np.linalg.norm(theta_delta))
                            if full_candidate else 0.0,
                            'initial_conditioning_distance': float(np.linalg.norm(phi_other - base[field.n:])),
                            'full_map_attempt_theta_torus_distance': float(np.linalg.norm(theta_delta)),
                            'full_map_attempt_iterations': iterations,
                            'full_map_attempt_residual_inf': residual_inf,
                            'full_map_homotopy_failed_at': failed_at,
                            'full_map_collision_candidate': full_candidate,
                            'main_distance': float(np.linalg.norm(main_delta)),
                            'main_torus_distance': float(np.linalg.norm(np.angle(np.exp(1j * main_delta)))),
                            'conditioning_distance': float(np.linalg.norm(cond_delta)),
                            'decoded_pixel_mse': mse,
                            'decoded_bitwise_equal': bool(np.array_equal(image_a, image_b)),
                            'scope': 'fp64 field Euler repeated; official decoder; not the release fp32 program; '
                                     'full-map root is numerical, not interval-certified',
                            'full_map_collision': False,
                            'full_map_numerical_collision': full_candidate,
                            'sampler_reachable': False})
                from .fullmap import (align_terminal_lifts, propagate_full_collision,
                                      readout_metrics)
                witness_row = certified[0]
                witness_class = int(witness_row['class_id'])
                witness_base = np.array(states[witness_class][int(cfg['witness_index'])], copy=True)
                phi_other = np.asarray(witness_row['candidate'], dtype=np.float64)
                attempts, success = [], None
                for candidate_class in classes:
                    attempt = propagate_full_collision(
                        field, witness_base, phi_other, candidate_class, h,
                        starts=int(cfg['starts']), seed=int(cfg['seed']),
                        decoder=decode)
                    attempts.append(attempt)
                    if attempt['accepted']:
                        success = attempt
                        break
                success_metrics = None
                if success is not None:
                    success_class = int(success['class_id'])
                    theta = np.asarray(success['theta_prime'], dtype=np.float64)
                    other = np.r_[theta, np.asarray(success['phi_other'], dtype=np.float64)]
                    za, zb = witness_base.copy(), other.copy()
                    for _ in range(10):
                        za = euler_map(field, za, h, success_class)
                        zb = euler_map(field, zb, h, success_class)
                    alignment = align_terminal_lifts(za, zb)
                    other_adjusted = other - 2.0 * np.pi * alignment['m']
                    zb2 = other_adjusted.copy()
                    for _ in range(10):
                        zb2 = euler_map(field, zb2, h, success_class)
                    success_metrics = {
                        'class_id': success_class,
                        'steps': 10,
                        'm': alignment['m'].tolist(),
                        'lift_adjusted_terminal_raw_inf': float(
                            np.linalg.norm(zb2 - za, np.inf)),
                    }
                    success_metrics.update(readout_metrics(
                        model, za, zb, zb2, field, adjusted_input=other_adjusted))
                fullmap_probe = {
                    'status': 'completed_numerical_homotopy',
                    'witness_class': witness_class,
                    'witness_index': int(cfg['witness_index']),
                    'witness_state_sha256': hashlib.sha256(
                        np.ascontiguousarray(witness_base).tobytes()).hexdigest(),
                    'h': h,
                    'target_conditioning_state': phi_other.tolist(),
                    'target_conditioning_state_sha256': hashlib.sha256(
                        np.ascontiguousarray(phi_other).tobytes()).hexdigest(),
                    'attempts': attempts,
                    'success_class': int(success['class_id']) if success is not None else None,
                    'success_metrics': success_metrics,
                    'full_map_numerical_collision': bool(success is not None),
                    'full_map_collision': False,
                    'interval_certified': False,
                    'sampler_reachable': False,
                    'scope': 'fp64 field Euler full-map collision along the h homotopy at a '
                             'fixed conditioning partner; numerical root only, not interval-certified, '
                             'not sampler-reachable, not the release fp32 program',
                }
            canonical_probe = {'status': 'not_run', 'reason': 'canonical_search disabled'}
            if cfg.get('canonical_search'):
                if not certified:
                    canonical_probe = {'status': 'not_run',
                                       'reason': 'no certified factor collision'}
                elif fullmap_probe.get('success_class') is None:
                    canonical_probe = {'status': 'not_run',
                                       'reason': 'no full-map torus collision to canonicalize'}
                else:
                    from .fullmap import canonical_collision, release_fp32_readout
                    target_class = int(fullmap_probe['success_class'])
                    witness_row = certified[0]
                    witness_class = int(witness_row['class_id'])
                    witness_state = np.array(
                        states[witness_class][int(cfg['witness_index'])], copy=True)
                    canonical_phi = np.asarray(witness_row['candidate'], dtype=np.float64)
                    canonical_attempts, canonical_success = [], None
                    for candidate_class in classes:
                        for candidate_index in range(len(states[candidate_class])):
                            theta_a = np.asarray(
                                states[candidate_class][candidate_index][:field.n],
                                dtype=np.float64)
                            base_state = np.r_[theta_a, witness_state[field.n:].copy()]
                            attempt = canonical_collision(
                                field, base_state, canonical_phi, target_class, h,
                                steps=10, starts=int(cfg['starts']), seed=int(cfg['seed']),
                                decoder=decode)
                            attempt['candidate_class'] = int(candidate_class)
                            attempt['candidate_index'] = int(candidate_index)
                            attempt['candidate_main_sha256'] = hashlib.sha256(
                                np.ascontiguousarray(theta_a).tobytes()).hexdigest()
                            attempt['conditioning_source_class'] = witness_class
                            attempt['conditioning_source_index'] = int(cfg['witness_index'])
                            canonical_attempts.append(attempt)
                            if attempt['accepted']:
                                canonical_success = attempt
                                break
                        if canonical_success is not None:
                            break
                    if canonical_success is None:
                        canonical_probe = {
                            'status': 'no_canonical_collision',
                            'target_class': target_class,
                            'witness_class': witness_class,
                            'witness_index': int(cfg['witness_index']),
                            'target_conditioning_state_sha256':
                                fullmap_probe['target_conditioning_state_sha256'],
                            'attempts': canonical_attempts,
                            'full_map_collision': False,
                            'interval_certified': False,
                            'sampler_reachable': False,
                            'scope': 'canonical-range search exhausted without an integer-mean lift',
                        }
                    else:
                        release = release_fp32_readout(
                            model, canonical_success['canonical_state_a'],
                            canonical_success['canonical_state_b'], target_class, field.n)
                        canonical_probe = {
                            'status': 'completed_canonical_collision',
                            'target_class': target_class,
                            'witness_class': witness_class,
                            'witness_index': int(cfg['witness_index']),
                            'target_conditioning_state_sha256':
                                fullmap_probe['target_conditioning_state_sha256'],
                            'attempts': canonical_attempts,
                            'success': canonical_success,
                            'release_fp32': release,
                            'full_map_collision': False,
                            'interval_certified': False,
                            'sampler_reachable': False,
                            'scope': ('canonical-range fp64 collision whose ten-step terminal '
                                      'lift has an integer mean; official readout equal in exact '
                                      'arithmetic; the release float32 program is checked '
                                      'separately and is not interval-certified'),
                        }
            result['collision_search'] = {'status': 'completed_numerical_multistart',
                'scope': 'conditioning factor only; not sampler reachable, not full-map collision',
                'budget': {'starts_per_class': int(cfg['starts']), 'max_evaluations_per_start': int(cfg['max_evaluations'])},
                'certification_method': 'interval Krawczyk attempted for distinct low-residual candidates',
                'certified_unique_factor_collisions': len(certified),
                'results': outcomes, 'propagation_probe': propagation,
                'fullmap_probe': fullmap_probe,
                'canonical_probe': canonical_probe,
                'sampler_reachability': {'status': 'not_checked',
                                         'reason': 'official sampler seed enumeration is a separate task; '
                                                   'root-solver states are not sampler-reachable evidence'}}
        elif cfg['experiment'] == 'E4':
            from .core import load_official
            from .e4 import run_e4
            model, _, _ = load_official(cfg['checkpoint'])
            inputs = np.concatenate([states[c] for c in classes], axis=0)
            labels = np.concatenate([np.full(len(states[c]), c, dtype=np.int64) for c in classes])
            quality = None
            if cfg['quality_features'] is not None:
                if not cfg['quality_features_sha256']:
                    raise ValueError('quality_features requires a frozen sha256')
                quality = {'path': cfg['quality_features'], 'sha256': cfg['quality_features_sha256']}
            result['e4'] = run_e4(model, field, inputs, labels, out / 'e4',
                                  rtol=float(cfg['rtol']), atol=float(cfg['atol']),
                                  strict_rtol=float(cfg['strict_rtol']),
                                  strict_atol=float(cfg['strict_atol']),
                                  quality_features=quality, quality_k=int(cfg['quality_k']),
                                  decode=True)
        atomic_json(out / 'result.json', result)
        manifest.update(status='completed', finished_unix=time.time(), result_sha256=digest(out / 'result.json'))
    except Exception as exc:
        (out / 'run.log').write_text(traceback.format_exc())
        manifest.update(status='failed', error=str(exc), finished_unix=time.time(), log_sha256=digest(out / 'run.log'))
        atomic_json(out / 'manifest.json', manifest)
        raise
    atomic_json(out / 'manifest.json', manifest)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    print(run(parser.parse_args().config))


if __name__ == '__main__': main()
