import json

import numpy as np
import pytest

from cdgauge_v5.check_bounds import check_block, check_result
from cdgauge_v5.core import Field, strict_bound


def tiny_field():
    return Field(np.zeros(1), np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)),
                 np.array([[[2.0]]]), 'standard', 1.0, 1.0, 1.0)


def test_check_block_accepts_exact_bound_and_rejects_tampering():
    block = strict_bound(tiny_field())['full']
    assert check_block(block)['margin_ok'] is True
    broken = dict(block)
    broken['M_upper'] = 0.0
    with pytest.raises(ValueError, match='not an upper bound'):
        check_block(broken)


def test_check_result_without_recompute(tmp_path):
    result = {'bounds': strict_bound(tiny_field())}
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(result))
    checked = check_result(path, recompute=False)
    assert checked['status'] == 'verified'
    assert checked['blocks']['full']['margin_ok'] is True
