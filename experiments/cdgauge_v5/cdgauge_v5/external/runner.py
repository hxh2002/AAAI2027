"""Resumable external audit runner for OT-Flow and source-level KOD checks.

Every task is identified by a hash of its resolved inputs (config task, model
identity, device class, dtype).  A completed task is reused only when that hash
and the artifact hashes still match; anything else is recomputed and the reason
is written to the event log.  Results are never silently substituted.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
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

from . import akorn, kod, kod_audit, otflow

EXTERNAL_BASE = {'experiment', 'model', 'output_root', 'seed', 'device', 'sources', 'negative_witnesses'}
OTFLOW_FIELDS = EXTERNAL_BASE | {'otflow_root', 'checkpoint', 'dtype', 'num_steps', 'stepper',
                                 'parity_states', 'finite_difference_states', 'finite_difference_step'}
KOD_FIELDS = {'experiment', 'model', 'output_root', 'seed', 'device', 'kod_root'}
KOD_SAMPLER_FIELDS = {'experiment', 'model', 'output_root', 'seed', 'device', 'kod_root', 'shim_root',
                      'checkpoint', 'num_states', 'coarsen', 'chunk_size'}
AKORN_FIELDS = {'experiment', 'model', 'output_root', 'seed', 'device', 'akorn_root', 'checkpoint',
                'arch', 'num_images', 'perturbations', 'perturbation_scale', 'collision_steps'}
SOURCE_FIELDS = {'name', 'kind', 'direction', 'tspan', 'count', 'num_steps'}


def utc_stamp():
    return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())


def sha256_file(path):
    return otflow.sha256(path)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    tmp.write_text(otflow.dumps(value))
    os.replace(tmp, path)
    return sha256_file(path)


def atomic_npy(path, array):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with open(tmp, 'wb') as handle:
        np.save(handle, np.ascontiguousarray(array), allow_pickle=False)
    os.replace(tmp, path)
    return sha256_file(path)


def append_event(path, record):
    record = {'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **record}
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(otflow.to_json(record), sort_keys=True) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def config_hash(cfg):
    payload = json.dumps(otflow.to_json(cfg), sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


def code_identity():
    here = Path(__file__).resolve().parent
    return {name: sha256_file(here / name) for name in ('otflow.py', 'kod.py', 'kod_sampler.py',
                                                        'kod_audit.py', 'akorn.py', 'runner.py')}


def task_key(cfg, source, identity):
    payload = {
        'config_sha256': config_hash(cfg),
        'code_sha256': code_identity(),
        'model': cfg['model'],
        'source': source,
        'identity': identity,
        'dtype': cfg.get('dtype'),
        'num_steps': cfg.get('num_steps'),
        'stepper': cfg.get('stepper'),
        'seed': cfg['seed'],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def device_class(device):
    return 'cuda' if str(device).startswith('cuda') else 'cpu'


def resolve_device(requested):
    import torch  # noqa: PLC0415

    if requested == 'auto':
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if requested.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError(f'device {requested} requested but CUDA is unavailable')
    return requested


def environment_record(device):
    import torch  # noqa: PLC0415

    return {
        'python': sys.executable,
        'python_version': sys.version,
        'platform': platform.platform(),
        'torch': torch.__version__,
        'cuda_version': torch.version.cuda,
        'device': device,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'cpu_count': os.cpu_count(),
        'threads': torch.get_num_threads(),
        'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
    }


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, dict):
        raise ValueError('config must be a mapping')
    model = cfg.get('model')
    if cfg.get('experiment') != 'EXT':
        raise ValueError('external audits require experiment: EXT')
    expected = (OTFLOW_FIELDS if model == 'otflow'
                else KOD_FIELDS if model == 'kod'
                else KOD_SAMPLER_FIELDS if model == 'kod_sampler'
                else AKORN_FIELDS if model == 'akorn' else None)
    if expected is None:
        raise ValueError(f'unsupported model: {model}')
    if set(cfg) != expected:
        raise ValueError(f'{model} config must contain exactly {sorted(expected)}; got {sorted(cfg)}')
    if model == 'kod':
        return cfg
    if model == 'kod_sampler':
        if int(cfg['num_states']) <= 0 or int(cfg['chunk_size']) <= 0:
            raise ValueError('num_states and chunk_size must be positive')
        coarsen = cfg['coarsen']
        if (not isinstance(coarsen, list) or not coarsen
                or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
                       for value in coarsen)):
            raise ValueError('coarsen must be a nonempty list of positive integers')
        if 1 not in coarsen:
            raise ValueError('coarsen must include 1 so the released configuration is always audited')
        return cfg
    if model == 'akorn':
        unknown = set(cfg['arch']) - set(akorn.ARCH_KEYS)
        if unknown or set(akorn.ARCH_KEYS) - set(cfg['arch']):
            raise ValueError(f'akorn arch must contain exactly {sorted(akorn.ARCH_KEYS)}; got '
                             f'{sorted(cfg["arch"])}')
        for name in ('num_images', 'perturbations', 'collision_steps'):
            if int(cfg[name]) <= 0:
                raise ValueError(f'{name} must be positive')
        if float(cfg['perturbation_scale']) <= 0:
            raise ValueError('perturbation_scale must be positive')
        return cfg
    if not isinstance(cfg['sources'], list) or not cfg['sources']:
        raise ValueError('sources must be a nonempty list')
    names = set()
    required_source = {'name', 'kind', 'direction', 'tspan', 'count'}
    for source in cfg['sources']:
        if not isinstance(source, dict) or not required_source <= set(source) <= SOURCE_FIELDS:
            raise ValueError(f'source entries must contain {sorted(required_source)} and only '
                             f'{sorted(SOURCE_FIELDS)}')
        if source['name'] in names:
            raise ValueError(f'duplicate source name: {source["name"]}')
        names.add(source['name'])
        if 'num_steps' in source and (isinstance(source['num_steps'], bool)
                                      or not isinstance(source['num_steps'], int)
                                      or source['num_steps'] <= 0):
            raise ValueError(f'source {source["name"]} num_steps must be a positive integer')
        if source['kind'] not in ('data', 'latent'):
            raise ValueError(f'source {source["name"]} has unsupported kind {source["kind"]}')
        if source['direction'] not in ('forward', 'inverse'):
            raise ValueError(f'source {source["name"]} has unsupported direction {source["direction"]}')
        if int(source['count']) <= 0:
            raise ValueError('source count must be positive')
        if len(source['tspan']) != 2 or float(source['tspan'][0]) == float(source['tspan'][1]):
            raise ValueError('tspan must contain two distinct times')
    if model == 'otflow':
        if cfg['stepper'] not in ('rk4', 'rk1'):
            raise ValueError('stepper must be rk4 or rk1')
        if int(cfg['num_steps']) <= 0:
            raise ValueError('num_steps must be positive')
        if cfg['dtype'] not in ('float64', 'float32'):
            raise ValueError('dtype must be float32 or float64')
    return cfg


class RunLock:
    def __init__(self, path):
        self.path = Path(path)
        self.handle = None

    def __enter__(self):
        self.handle = open(self.path, 'w', encoding='utf-8')
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.handle.close()
            raise RuntimeError(f'run directory is locked by another process: {self.path}') from exc
        self.handle.write(f'pid={os.getpid()} started={utc_stamp()}\n')
        self.handle.flush()
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


def find_resumable(output_root, digest):
    root = Path(output_root)
    if not root.is_dir():
        return None
    candidates = []
    for entry in root.iterdir():
        manifest = entry / 'manifest.json'
        if entry.is_dir() and manifest.is_file():
            try:
                value = json.loads(manifest.read_text())
            except json.JSONDecodeError:
                continue
            if value.get('config_sha256') == digest:
                candidates.append(entry)
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def completed_result(task_path, expected_key, task_dir):
    if not task_path.is_file():
        return None, 'missing result'
    try:
        result = json.loads(task_path.read_text())
    except json.JSONDecodeError:
        return None, 'unreadable result'
    if result.get('task_key') != expected_key:
        return None, 'task key changed'
    if result.get('status') != 'completed':
        return None, f'status {result.get("status")}'
    for artifact in result.get('artifacts', []):
        path = task_dir / artifact['name']
        if not path.is_file() or sha256_file(path) != artifact['sha256']:
            return None, f'artifact mismatch: {artifact["name"]}'
    return result, 'reused'


def run_otflow(cfg, run_dir, events):
    import torch  # noqa: PLC0415

    device = resolve_device(cfg['device'])
    dtype = cfg['dtype']
    torch_dtype = getattr(torch, dtype)
    net, metadata = otflow.load_checkpoint(cfg['checkpoint'], cfg['otflow_root'], device='cpu')
    net = net.to(device=device, dtype=torch_dtype)
    metadata['audit_dtype'] = dtype
    metadata['audit_device'] = device
    metadata['structure'] = otflow.structure_audit(net, metadata)
    metadata['official_source'] = otflow.source_manifest(cfg['otflow_root'])
    reference, reference_meta = otflow.load_reference_states(cfg['otflow_root'], device=device, dtype=dtype)
    metadata['reference_states'] = reference_meta

    identity = {
        'checkpoint_sha256': metadata['checkpoint_sha256'],
        'source_files': metadata['official_source']['files'],
        'data_dimension': metadata['data_dimension'],
    }
    tasks = []
    for source in cfg['sources']:
        steps = int(source.get('num_steps', cfg['num_steps']))
        key = task_key(cfg, {**source, 'num_steps': steps},
                       {'otflow': identity, 'device_class': device_class(device)})
        task_dir = run_dir / 'tasks' / source['name']
        task_path = task_dir / 'result.json'
        task_dir.mkdir(parents=True, exist_ok=True)
        previous, reason = completed_result(task_path, key, task_dir)
        if previous is not None:
            append_event(events, {'event': 'task_reused', 'task': source['name'], 'task_key': key})
            tasks.append({'source': source['name'], 'status': 'reused', 'result': previous,
                          'result_sha256': sha256_file(task_path)})
            continue
        append_event(events, {'event': 'task_start', 'task': source['name'], 'task_key': key, 'reason': reason})
        started = time.time()
        result = audit_otflow_task(cfg, source, steps, net, metadata, reference, device,
                                   torch_dtype, key, task_dir, events)
        result['wall_time_seconds'] = time.time() - started
        result_sha = atomic_json(task_path, result)
        append_event(events, {'event': 'task_completed', 'task': source['name'], 'task_key': key,
                              'wall_time_seconds': result['wall_time_seconds'],
                              'negative': result['counts']['negative'],
                              'result_sha256': result_sha})
        tasks.append({'source': source['name'], 'status': 'completed', 'result': result,
                      'result_sha256': result_sha})
    return metadata, tasks


def audit_otflow_task(cfg, source, steps, net, metadata, reference, device, torch_dtype, key, task_dir, events):
    import torch  # noqa: PLC0415

    d = int(metadata['data_dimension'])
    tspan = [float(value) for value in source['tspan']]
    num_steps = int(steps)
    alph = metadata['alpha']
    stepper = cfg['stepper']
    count = int(source['count'])
    if source['kind'] == 'data':
        if count > reference.shape[0]:
            raise ValueError(f'source {source["name"]} requests {count} rows but only '
                             f'{reference.shape[0]} reference states exist')
        states = reference[:count].detach()
        state_source = 'official_miniboone_test'
    else:
        states = otflow.latent_states(count, d, cfg['seed'], device=device, dtype=cfg['dtype'])
        state_source = 'seeded_standard_normal'

    parity_rows = []
    with torch.no_grad():
        probe = states[:min(int(cfg['parity_states']), count)]
        ours = otflow.xmap(net, probe, tspan, num_steps, alph, stepper).cpu()
        official = otflow.official_xmap(net, probe, tspan, num_steps, alph, stepper,
                                        root=cfg['otflow_root']).cpu()
        parity_error = (ours - official).abs().max().item()
        parity_scale = max(1.0, ours.abs().max().item())
        parity_rows.append({
            'states': int(probe.shape[0]),
            'max_abs_error': parity_error,
            'tolerance': 1e-9 if cfg['dtype'] == 'float64' else 2e-5,
            'passed': bool(parity_error <= (1e-9 if cfg['dtype'] == 'float64' else 2e-5) * parity_scale),
            'comparison': 'position block of src.OTFlowProblem.integrate versus cdgauge xmap',
        })
    if not parity_rows[0]['passed']:
        raise AssertionError(f'official parity failed: {parity_rows[0]}')

    rows, witnesses = [], []
    artifacts = []
    started = time.time()
    for index in range(count):
        state = states[index:index + 1].reshape(d)
        matrix = otflow.jacobian(net, state, tspan, num_steps, alph, stepper)
        stats = otflow.determinant_stats(matrix)
        row = {'index': index, **stats, 'state_sha256': hashlib.sha256(
            np.ascontiguousarray(state.detach().cpu().numpy()).tobytes()).hexdigest()}
        rows.append(row)
        if stats['sign'] < 0:
            name = f'witness_{len(witnesses):03d}.npy'
            digest = atomic_npy(task_dir / name, state.detach().cpu().numpy())
            matrix_name = f'witness_{len(witnesses):03d}_jacobian.npy'
            matrix_digest = atomic_npy(task_dir / matrix_name, matrix.detach().cpu().numpy())
            artifacts.extend([{'name': name, 'sha256': digest},
                              {'name': matrix_name, 'sha256': matrix_digest}])
            witnesses.append({**row, 'state_file': name, 'state_sha256': digest,
                              'jacobian_file': matrix_name, 'jacobian_sha256': matrix_digest,
                              'det_sign_high_precision': otflow.determinant_sign_high_precision(matrix),
                              'evidence_level': 'numerical_float_no_certificate'})
        if index % 16 == 0:
            append_event(events, {'event': 'task_progress', 'task': source['name'], 'index': index,
                                  'elapsed_seconds': time.time() - started})

    fd_rows = []
    for index in range(min(int(cfg['finite_difference_states']), count)):
        state = states[index:index + 1].reshape(d)
        exact = otflow.jacobian(net, state, tspan, num_steps, alph, stepper)
        approx = otflow.jacobian_finite_difference(net, state, tspan, num_steps, alph, stepper,
                                                   step=float(cfg['finite_difference_step']))
        error = (exact - approx).abs().max().item()
        fd_rows.append({'index': index, 'max_abs_error': error,
                        'step': float(cfg['finite_difference_step']),
                        'scale': float(exact.abs().max().item()),
                        'relative_error': error / max(1e-30, float(exact.abs().max().item())),
                        'evidence_level': 'numerical_cross_check'})

    signs = np.array([row['sign'] for row in rows])
    logabs = np.array([row['logabsdet'] for row in rows])
    sigmin = np.array([row['sigma_min'] for row in rows])
    cond = np.array([row['condition'] for row in rows])
    witnesses.sort(key=lambda item: item['logabsdet'])
    return {
        'task_key': key,
        'status': 'completed',
        'model': 'otflow',
        'source': source['name'],
        'state_source': state_source,
        'direction': source['direction'],
        'tspan': tspan,
        'num_steps': num_steps,
        'stepper': stepper,
        'dtype': cfg['dtype'],
        'device': resolve_device(cfg['device']),
        'states': count,
        'parity': parity_rows,
        'counts': {'negative': int((signs < 0).sum()), 'zero': int((signs == 0).sum()),
                  'positive': int((signs > 0).sum())},
        'logabsdet': {'min': float(logabs.min()), 'max': float(logabs.max()),
                      'median': float(np.median(logabs))},
        'sigma_min': {'min': float(sigmin.min()), 'median': float(np.median(sigmin))},
        'condition': {'min': float(cond.min()), 'median': float(np.median(cond)),
                      'max': float(cond.max())},
        'rows': rows,
        'negative_witnesses': witnesses[:int(cfg['negative_witnesses'])],
        'negative_witnesses_found': len(witnesses),
        'finite_difference': fd_rows,
        'artifacts': artifacts,
        'evidence_level': 'descriptive float arithmetic on the released checkpoint',
        'claim_boundary': ('negative determinants are numerical candidates tied to saved states; '
                           'no interval certificate is claimed; absence of a negative sign in this '
                           'finite sample is not a global invertibility proof; the structural degree-'
                           'one argument is exact for the released expressions but does not by itself '
                           'certify a particular Jacobian sign'),
    }


def run_kod(cfg, run_dir, events):
    metadata, tasks = kod.audit(cfg, run_dir, events)
    return metadata, tasks


def main(argv=None):
    parser = argparse.ArgumentParser(description='Resumable external CD-GAUGE audits')
    parser.add_argument('config', help='YAML config path')
    parser.add_argument('--run-dir', default=None, help='existing run directory to continue')
    parser.add_argument('--resume-latest', action='store_true',
                        help='reuse the most recent run with the same config hash')
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    digest = config_hash(cfg)
    output_root = Path(cfg['output_root'])
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        manifest_path = run_dir / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(f'run directory has no manifest: {run_dir}')
        stored = json.loads(manifest_path.read_text())
        if stored.get('config_sha256') != digest:
            raise ValueError('config does not match the existing run; refusing to mix identities')
    elif args.resume_latest:
        run_dir = find_resumable(output_root, digest)
        if run_dir is None:
            raise FileNotFoundError('no run with this config hash was found')
    else:
        output_root.mkdir(parents=True, exist_ok=True)
        run_dir = output_root / f'{utc_stamp()}-{digest[:12]}'
        run_dir.mkdir(parents=True, exist_ok=False)
    events = run_dir / 'events.jsonl'
    with RunLock(run_dir / 'run.lock'):
        manifest_path = run_dir / 'manifest.json'
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            append_event(events, {'event': 'resume', 'run_dir': str(run_dir), 'config_sha256': digest})
        else:
            manifest = {'config_sha256': digest, 'config': cfg, 'started_utc': utc_stamp(),
                        'runner': 'cdgauge_v5.external.runner', 'code_sha256': code_identity()}
            append_event(events, {'event': 'run_start', 'run_dir': str(run_dir), 'config_sha256': digest})
        manifest['environment'] = environment_record(resolve_device(cfg['device']))
        manifest['code_sha256'] = code_identity()
        atomic_json(manifest_path, manifest)
        (run_dir / 'config.yaml').write_text(Path(args.config).read_text())

        try:
            if cfg['model'] == 'otflow':
                metadata, tasks = run_otflow(cfg, run_dir, events)
            elif cfg['model'] == 'akorn':
                metadata, tasks = akorn.audit(cfg, run_dir, events)
            elif cfg['model'] == 'kod_sampler':
                metadata, tasks = kod_audit.audit(cfg, run_dir, events)
            else:
                metadata, tasks = run_kod(cfg, run_dir, events)
            manifest['model_metadata'] = metadata
            summary = summarise(cfg, tasks)
            manifest['tasks'] = [{'source': item['source'], 'status': item['status'],
                                  'result_sha256': item['result_sha256']} for item in tasks]
            manifest['status'] = summary['status']
            manifest['finished_utc'] = utc_stamp()
            atomic_json(manifest_path, manifest)
            summary_sha = atomic_json(run_dir / 'summary.json', summary)
            append_event(events, {'event': 'run_completed', 'summary_sha256': summary_sha,
                                  'status': summary['status']})
        except Exception as exc:  # recorded, then re-raised so the process fails loudly
            manifest['status'] = 'failed'
            manifest['error'] = f'{type(exc).__name__}: {exc}'
            manifest['traceback'] = traceback.format_exc()
            atomic_json(manifest_path, manifest)
            append_event(events, {'event': 'run_failed', 'error': manifest['error']})
            raise
    print(json.dumps({'run_dir': str(run_dir), 'status': manifest['status']}, indent=2))
    return run_dir


def summarise(cfg, tasks):
    if cfg['model'] == 'kod':
        return {'model': 'kod', 'status': 'completed_source_audit_only', 'tasks': tasks,
                'runtime_audit': ('no official pretrained checkpoint was available; only source-level '
                                  'structure was audited')}
    if cfg['model'] == 'kod_sampler':
        per_task = []
        for item in tasks:
            result = item['result']
            per_task.append({
                'task': item['source'],
                'coarsen': result['coarsen'],
                'released_configuration': result['released_configuration'],
                'states': result['states'],
                'steps_per_state': result['steps_per_state'],
                'negative_steps': result['counts']['negative_steps'],
                'states_with_negative_step': result['counts']['states_with_negative_step'],
                'terminal_sign': [row['terminal_sign'] for row in result['rows']],
                'min_logabsdet_step': min(row['logabsdet_min_step'] for row in result['rows']),
                'max_logabsdet_step': max(max(row['first_step']['logabsdet'], row['last_step']['logabsdet'])
                                          for row in result['rows']),
                'order_parameter_min': min(row['order_parameter_min'] for row in result['rows']),
                'wall_time_seconds': result.get('wall_time_seconds'),
            })
        return {'model': 'kod_sampler', 'status': 'completed',
                'provenance': 'self_trained_reproduction_not_official_release',
                'checkpoint_sha256': tasks[0]['result'].get('checkpoint_sha256'),
                'tasks': per_task,
                'evidence_level': 'descriptive float arithmetic on a self-trained checkpoint',
                'claim_boundary': ('the released sampler is stochastic; this audits a frozen-noise conditional '
                                   'lift; coarsen>1 is an intervention, not the released configuration; no '
                                   'interval certificate is claimed')}
    if cfg['model'] == 'akorn':
        result = tasks[0]['result']
        return {'model': 'akorn', 'status': 'completed',
                'provenance': result['provenance'],
                'audited_object': result['audited_object'],
                'deterministic_given_x0_and_c': result['deterministic_given_x0_and_c'],
                'identity_lift_applicable': result['identity_lift_applicable'],
                'sphere_invariant': result['sphere_invariant'],
                'radial_null_direction': result['radial_null_direction'],
                'tangent_gain': result['tangent_gain'],
                'collapse_min_ratio': min(row['collapse']['ratio'] for row in result['rows']),
                'checkpoint_sha256': result['checkpoint']['checkpoint_sha256'],
                'evidence_level': result['evidence_level'],
                'claim_boundary': result['claim_boundary']}
    per_source = []
    totals = {'states': 0, 'negative': 0, 'zero': 0, 'positive': 0}
    for item in tasks:
        result = item['result']
        if 'counts' not in result:
            per_source.append({'source': item['source'], 'status': item['status']})
            continue
        totals['states'] += result['states']
        for name in ('negative', 'zero', 'positive'):
            totals[name] += result['counts'][name]
        per_source.append({
            'source': item['source'], 'status': item['status'], 'direction': result['direction'],
            'states': result['states'], 'counts': result['counts'],
            'logabsdet_min': result['logabsdet']['min'], 'condition_max': result['condition']['max'],
            'parity_error': result['parity'][0]['max_abs_error'],
            'negative_witnesses_found': result['negative_witnesses_found'],
            'wall_time_seconds': result.get('wall_time_seconds'),
        })
    return {'model': 'otflow', 'status': 'completed', 'dtype': cfg['dtype'],
            'num_steps': cfg['num_steps'], 'stepper': cfg['stepper'],
            'totals': totals, 'per_source': per_source,
            'evidence_level': 'descriptive float arithmetic, not certificates',
            'claim_boundary': ('counts describe the saved finite samples only; per-direction sign '
                               'statistics are not pooled into a prevalence estimate')}


if __name__ == '__main__':
    main()
