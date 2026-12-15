"""Source-level audit of Kuramoto Orientation Diffusion Models (NeurIPS 2025).

The official repository publishes training and sampling code but, as of the
pinned commit, no checkpoint files and no release assets.  A trained model is
therefore not available for a Jacobian audit, and this module does not train a
replacement silently.  What it can establish is the *form* of the released
sampling update and whether CD-GAUGE's periodic identity-lift hypotheses hold.

Findings recorded from the source:

* the reverse step adds Gaussian noise ``noise_st * w`` with
  ``w = torch.randn_like(x)``, so the released sampler is stochastic;
* the state is explicitly wrapped with ``phase_modulate`` after every update,
  which is a torus projection rather than the identity-plus-periodic form on
  R^d used by Theorem 1;
* the drift combines a Kuramoto coupling term with a learned score network, so
  the name "Kuramoto" alone does not imply the Un-0 update structure;
* ``train_orientation_diffusion.py`` imports ``patch_ae``, which is absent from
  the repository, so the published training script is not runnable as-is.

These are source-inspection facts, not numerical results on a trained model.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import sys
import os
import subprocess
import time
from pathlib import Path

DEFAULT_ROOT = Path(str(Path(__file__).resolve().parents[3]/'external/OrientationDiffusion'))
UPSTREAM = 'https://github.com/KingJamesSong/OrientationDiffusion'
PAPER = 'https://arxiv.org/abs/2509.15328'
TRACKED = ('README.md', 'train_orientation_diffusion.py', 'modules.py', 'utils.py', 'dataset.py',
           'fid_evaluation.py', 'nse_pde.py')
WEIGHT_SUFFIXES = ('.pth', '.pt', '.ckpt', '.safetensors', '.bin')
MARKERS = (
    ('noise_term', 'train_orientation_diffusion.py', 'torch.randn_like'),
    ('wrap_function', 'train_orientation_diffusion.py', '(x + numpy.pi) % (2 * numpy.pi) - numpy.pi'),
    ('sampler_update', 'train_orientation_diffusion.py',
     'x = x - self.coupling_st[i]*deltax + (self.noise_st[i]**2) * score + self.noise_st[i]*w'),
    ('score_projection', 'train_orientation_diffusion.py',
     'score = -sin_score * torch.sin(angle) + cos_score * torch.cos(angle)'),
    ('missing_patch_ae_import', 'train_orientation_diffusion.py', 'from patch_ae import *'),
    ('noise_schedule', 'train_orientation_diffusion.py',
     'torch.linspace(noise_start, noise_end, self.noise_steps).sqrt()'),
    ('sampler_steps_default', 'train_orientation_diffusion.py', 'noise_steps=100'),
)


def sha256(path):
    value = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def resolve_root(root=None):
    path = Path(root or os.environ.get('CDGAUGE_KOD_ROOT', DEFAULT_ROOT)).resolve()
    if not (path / 'train_orientation_diffusion.py').is_file():
        raise FileNotFoundError(f'KOD source root not found: {path}')
    return path


def git_commit(root):
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def find_weights(root):
    return sorted(str(path.relative_to(root)) for path in Path(root).rglob('*')
                  if path.is_file() and path.suffix.lower() in WEIGHT_SUFFIXES)


def excerpt(root, filename, needle):
    path = Path(root) / filename
    if not path.is_file():
        return None
    for number, line in enumerate(path.read_text(errors='replace').splitlines(), start=1):
        if needle in line:
            return {'file': filename, 'line': number, 'text': line.strip(),
                    'active': not line.strip().startswith('#')}
    return None


def occurrences(root, filename, needle):
    path = Path(root) / filename
    if not path.is_file():
        return []
    found = []
    for number, line in enumerate(path.read_text(errors='replace').splitlines(), start=1):
        if needle in line:
            found.append({'file': filename, 'line': number, 'text': line.strip(),
                          'active': not line.strip().startswith('#')})
    return found


def method_span(root, filename, method):
    """Line span of a method body, used to separate ``sample`` from ``sample_noise``."""
    path = Path(root) / filename
    if not path.is_file():
        return None
    lines = path.read_text(errors='replace').splitlines()
    start = None
    for number, line in enumerate(lines, start=1):
        if line.strip().startswith(f'def {method}('):
            start = number
            break
    if start is None:
        return None
    stop = len(lines)
    for number in range(start + 1, len(lines) + 1):
        line = lines[number - 1]
        if line.startswith('    def ') or (line and not line.startswith((' ', '\t'))):
            stop = number - 1
            break
    return {'start': start, 'stop': stop}


def source_tree(root, filename):
    path = Path(root) / filename
    return ast.parse(path.read_text()) if path.is_file() else ast.Module(body=[], type_ignores=[])


def source_evidence(filename, node):
    return {'file': filename, 'line': node.lineno, 'expression': ast.unparse(node)}


def source_member(tree, *names):
    for name in names:
        tree = next((node for node in tree.body
                     if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name), None)
        if tree is None:
            return None
    return tree


def literal_record(filename, node):
    record = source_evidence(filename, node)
    try:
        record.update(status='literal', value=ast.literal_eval(node))
    except (ValueError, TypeError):
        record['status'] = 'skipped_non_literal'
    return record


def source_configuration(root):
    """仅解析源码字面量，不导入或执行上游训练代码。"""
    train_file = 'train_orientation_diffusion.py'
    train = source_tree(root, train_file)
    modules = source_tree(root, 'modules.py')
    defaults = {}
    for name, tree, filename in (('OrientationDiffusion', train, train_file),
                                  ('UNet', modules, 'modules.py')):
        constructor = source_member(tree, name, '__init__')
        values = {}
        if constructor is not None:
            args = constructor.args
            pairs = list(zip((args.posonlyargs + args.args)[-len(args.defaults):], args.defaults))
            pairs += list(zip(args.kwonlyargs, args.kw_defaults))
            values = {arg.arg: literal_record(filename, value) for arg, value in pairs if value is not None}
        defaults[name] = values
    launch = source_member(train, 'launch')
    assignments = {}
    if launch is not None:
        for node in ast.walk(launch):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                            and target.value.id == 'args' and node.value is not None):
                        assignments[target.attr] = literal_record(train_file, node.value)
    training = source_member(train, 'train_dsm')
    ema = [literal_record(train_file, node.args[0]) for node in ast.walk(training)
           if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
           and node.func.id == 'EMA' and node.args] if training is not None else []
    sample = source_member(train, 'OrientationDiffusion', 'sample')
    expected = ast.parse('reversed(range(1, self.noise_steps))', mode='eval').body
    loops = []
    if sample is not None:
        for node in ast.walk(sample):
            if not isinstance(node, ast.For):
                continue
            iterator = node.iter
            if (isinstance(iterator, ast.Call) and isinstance(iterator.func, ast.Name)
                    and iterator.func.id == 'tqdm' and iterator.args):
                iterator = iterator.args[0]
            if ast.dump(iterator) == ast.dump(expected):
                loops.append(iterator)
    steps = defaults['OrientationDiffusion'].get('noise_steps', {}).get('value')
    schedule = {'expression_matched': bool(loops), 'schedule_entries_default': steps,
                'updates_default': max(0, steps - 1) if loops and type(steps) is int else None,
                'evidence': [source_evidence(train_file, node) for node in loops],
                'scope': 'constructor defaults; launch call overrides are not evaluated'}
    checkpoints = []
    for node in ast.walk(train):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != 'os.path.join':
            continue
        parts = []
        for arg in node.args:
            if ast.unparse(arg) == 'args.run_name':
                parts.append(assignments.get('run_name', {}).get('value'))
            elif isinstance(arg, ast.JoinedStr) and all(isinstance(v, ast.Constant) for v in arg.values):
                parts.append(''.join(v.value for v in arg.values))
            else:
                try:
                    parts.append(ast.literal_eval(arg))
                except (ValueError, TypeError):
                    parts.append(None)
        if (parts and all(isinstance(part, str) for part in parts)
                and parts[-1] == 'ema_ckpt.pt'):
            checkpoints.append({**source_evidence(train_file, node), 'path': str(Path(*parts))})
    return {'constructor_defaults': defaults, 'launch_args': assignments, 'train_dsm_ema': ema,
            'sample_schedule': schedule, 'checkpoint_default': checkpoints[0]['path'] if checkpoints else None,
            'checkpoint_evidence': checkpoints}


def dependency_diagnostics(root):
    """静态汇总导入，并只通过发行包元数据查询当前环境版本。"""
    root = Path(root)
    local_names = {Path(name).stem for name in TRACKED if name.endswith('.py')} | {'patch_ae', 'two_dim'}
    imports = {}
    local = {}
    for filename in TRACKED:
        if not filename.endswith('.py'):
            continue
        for node in ast.walk(source_tree(root, filename)):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split('.')[0]
                if top in local_names:
                    local.setdefault(top, []).append(source_evidence(filename, node))
                elif top not in sys.stdlib_module_names:
                    imports.setdefault(top, []).append(source_evidence(filename, node))
                    if name == 'torch.utils.tensorboard':
                        imports.setdefault('tensorboard', []).append(source_evidence(filename, node))
    missing = {name: evidence for name, evidence in local.items()
               if not (root / f'{name}.py').is_file() and not (root / name / '__init__.py').is_file()}
    mapping = importlib.metadata.packages_distributions()
    aliases = {'PIL': 'Pillow', 'pytorch_fid': 'pytorch-fid'}
    third_party = {}
    for name, evidence in sorted(imports.items()):
        distributions = mapping.get(name) or [aliases.get(name, name)]
        versions = {}
        for distribution in distributions:
            try:
                versions[distribution] = {'installed': True, 'version': importlib.metadata.version(distribution)}
            except importlib.metadata.PackageNotFoundError:
                versions[distribution] = {'installed': False, 'version': None}
        third_party[name] = {'distributions': versions, 'evidence': evidence}
    return {'missing_local_imports': sorted(missing), 'missing_local_import_evidence': missing,
            'third_party_imports': third_party, 'runtime_executed': False,
            'version_scope': 'installed distribution metadata only; no importability or compatibility claim',
            'training_script_runnable_as_published': False if missing else None}


def manifest(root):
    root = resolve_root(root)
    return {
        'root': str(root),
        'git_commit': git_commit(root),
        'upstream': UPSTREAM,
        'paper': PAPER,
        'files': {name: sha256(root / name) for name in TRACKED if (root / name).is_file()},
        'missing_files': [name for name in TRACKED if not (root / name).is_file()],
        'weights_found': find_weights(root),
        'source_configuration': source_configuration(root),
        'dependencies': dependency_diagnostics(root),
        'weight_search_scope': ('files under the pinned checkout only; absence here is not a claim about '
                                'author-hosted assets outside the repository'),
    }


def structure_audit(root):
    root = resolve_root(root)
    markers = {name: excerpt(root, filename, needle) for name, filename, needle in MARKERS}
    wrap_hits = occurrences(root, 'train_orientation_diffusion.py', 'phase_modulate(x)')
    spans = {name: method_span(root, 'train_orientation_diffusion.py', name)
             for name in ('sample', 'sample_noise')}
    wrap_by_method = {}
    for name, span in spans.items():
        if span is None:
            wrap_by_method[name] = None
            continue
        wrap_by_method[name] = [hit for hit in wrap_hits
                                if span['start'] <= hit['line'] <= span['stop']]
    patch_ae_present = any((root / candidate).is_file() for candidate in ('patch_ae.py', 'patch_ae/__init__.py'))
    dependencies = dependency_diagnostics(root)
    unet_forward = source_member(source_tree(root, 'modules.py'), 'UNet', 'forward')
    input_encoding = ast.parse('x = torch.cat([x.cos(), x.sin()], dim=1)').body[0]
    input_hits = [source_evidence('modules.py', node) for node in ast.walk(unet_forward)
                  if isinstance(node, ast.Assign) and ast.dump(node) == ast.dump(input_encoding)
                  ] if unet_forward is not None else []
    periodic_evidence = {
        'unet_input': input_hits,
        'angle_space_projection': markers['score_projection'],
        'maxpool': excerpt(root, 'modules.py', 'nn.MaxPool2d(2)'),
    }
    return {
        'markers': markers,
        'method_spans': spans,
        'wrap_occurrences': wrap_hits,
        'wrap_by_method': wrap_by_method,
        'patch_ae_present': patch_ae_present,
        'missing_local_imports': dependencies['missing_local_imports'],
        'missing_local_import_evidence': dependencies['missing_local_import_evidence'],
        'training_script_runnable_as_published': dependencies['training_script_runnable_as_published'],
        'runtime_executed': False,
        'score_periodic_encoding_evidence': periodic_evidence,
        'score_coordinatewise_periodic_encoding': bool(input_hits and markers['score_projection']),
        'score_periodicity_scope': 'for fixed timestep, UNet uses cos/sin of every input phase; '
                                   'angle_space projects using sin/cos, not merely wrapped inputs',
        'conditional_lift_requires_separate_audit': True,
        'conditional_lift_candidate': 'freeze the noise path and remove post-update wrap; '
                                      'periodic score encoding does not exclude this candidate',
        'smooth_theorem_applicability': None,
        'smoothness_caveats': ['MaxPool2d may fail to be C1 at ties; '
                               'periodic encoding alone does not establish smooth theorem hypotheses'],
        'released_sampler_stochastic': markers['noise_term'] is not None,
        'explicit_wrap': markers['wrap_function'] is not None,
        'post_update_wrap_in_sample': any(hit['active'] for hit in (wrap_by_method.get('sample') or [])),
        'post_update_wrap_in_sample_noise': any(hit['active'] for hit in (wrap_by_method.get('sample_noise') or [])),
        'update_form': ('x_{k+1} = wrap(x_k - c_k * coupling(x_k) + s_k^2 * score(x_k, k) + s_k * w_k), '
                        'w_k ~ N(0, I)'),
        'sampler_variants_differ': bool(
            any(hit['active'] for hit in (wrap_by_method.get('sample') or []))
            and not any(hit['active'] for hit in (wrap_by_method.get('sample_noise') or []))),
        'periodic_identity_lift_applicable': False,
        'periodic_identity_lift_scope': 'released stochastic wrapped sampler only',
        'periodic_identity_lift_reasons': [
            'the released sampler is stochastic; a frozen-noise path is a different object',
            'phase_modulate applies an explicit torus wrap rather than leaving x + u(x) on R^d',
        ],
        'un0_shared_factor_applicable': False,
        'un0_shared_factor_reason': ('KOD has no autonomous class-independent low-dimensional factor '
                                     'reported in the source; every pixel phase is coupled to the score field'),
        'evidence_level': 'source_code_inspection',
        'claim_boundary': ('no model weights were available, so no Jacobian, determinant, or collision claim '
                           'is made for KOD; a source-level NOT_APPLICABLE verdict is not an empirical finding '
                           'about trained KOD checkpoints'),
    }


def audit(cfg, run_dir, events):
    """Static audit only; recorded as blocked because no checkpoint is published."""
    from .runner import append_event, atomic_json, code_identity  # noqa: PLC0415 - circular-safe import

    root = resolve_root(cfg['kod_root'])
    metadata = {
        'model': 'kod',
        'source': manifest(root),
        'structure': structure_audit(root),
        'runtime_status': 'blocked_missing_published_checkpoint' if not find_weights(root) else 'weights_present',
        'audited_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    task_dir = Path(run_dir) / 'tasks' / 'source_audit'
    task_dir.mkdir(parents=True, exist_ok=True)
    result = {
        'task_key': hashlib.sha256(json.dumps({'metadata': metadata, 'code_sha256': code_identity()},
                                              sort_keys=True).encode()).hexdigest(),
        'status': 'completed' if not find_weights(root) else 'weights_present_not_yet_audited',
        **metadata,
    }
    result_sha = atomic_json(task_dir / 'result.json', result)
    append_event(events, {'event': 'task_completed', 'task': 'source_audit', 'result_sha256': result_sha,
                          'runtime_status': metadata['runtime_status']})
    return metadata, [{'source': 'source_audit', 'status': result['status'], 'result': result,
                       'result_sha256': result_sha}]
