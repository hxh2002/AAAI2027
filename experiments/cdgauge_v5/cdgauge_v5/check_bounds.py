from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from .core import extract_checkpoint, strict_bound


def _fraction(value):
    return Fraction(value)


def check_block(block):
    row_max = _fraction(block['row_max_exact'])
    col_max = _fraction(block['col_max_exact'])
    upper = block['M_upper']
    if upper < 0:
        raise ValueError('M_upper must be nonnegative')
    if Fraction(upper) ** 2 < row_max * col_max:
        raise ValueError('M_upper is not an upper bound for sqrt(row_max*col_max)')
    if block['h_pos'] is not None:
        product = Fraction(block['h_pos']) * Fraction(upper)
        if not product < 1:
            raise ValueError('h_pos does not satisfy the strict Neumann margin')
    if not block['M_square_ge_row_col_product']:
        raise ValueError('stored certificate flag contradicts the exact inequality')
    return {'row_max_exact': block['row_max_exact'], 'col_max_exact': block['col_max_exact'],
            'M_upper': upper, 'h_pos': block['h_pos'], 'margin_ok': True}


def check_result(path, recompute=True):
    result = json.loads(Path(path).read_text())
    bounds = result['bounds']
    blocks = {'factor': bounds['factor'], 'main_internal': bounds['main_internal'],
              'full': bounds['full']}
    for c, entry in bounds.get('per_class', {}).items():
        for name in ('main', 'drive', 'cond', 'full'):
            blocks[f'class{c}/{name}'] = entry[name]
    checked = {name: check_block(block) for name, block in blocks.items()}
    output = {'status': 'verified', 'blocks': checked}
    if recompute:
        checkpoint = result['checkpoint']['checkpoint']
        field, snapshot = extract_checkpoint(checkpoint)
        if snapshot['checkpoint_sha256'] != result['checkpoint']['checkpoint_sha256']:
            raise ValueError('checkpoint sha256 differs from the recorded run')
        recomputed = strict_bound(field)
        for name in ('factor', 'main_internal', 'full'):
            if recomputed[name]['M_upper'] != bounds[name]['M_upper']:
                raise ValueError(f'recomputed {name} bound differs from the recorded run')
        if recomputed['full']['h_pos'] != bounds['full']['h_pos']:
            raise ValueError('recomputed full h_pos differs from the recorded run')
        output.update({'recomputed': True, 'checkpoint_sha256': snapshot['checkpoint_sha256']})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('result')
    parser.add_argument('--no-recompute', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check_result(args.result, recompute=not args.no_recompute), sort_keys=True))


if __name__ == '__main__':
    main()
