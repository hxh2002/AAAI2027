import json
from pathlib import Path

import numpy as np
import pytest

from cdgauge_v5.certify import factor_certificate, replay, sha256, write_bundle
from cdgauge_v5.core import extract_checkpoint


CHECKPOINT = str(Path(__file__).resolve().parents[2]/'cdgauge_v6/weights/cifar10_n1024.pt')


def _bundle(tmp_path):
    field, snapshot = extract_checkpoint(CHECKPOINT)
    phi = np.zeros(field.m)
    certificate = factor_certificate(field, phi, 0.1, 'euler', bits=120)
    path = tmp_path / 'bundle.json'
    digest = write_bundle(path, snapshot, phi, 0.1, 'euler', certificate)
    return field, path, digest


def test_bundle_replays_and_rejects_file_tampering(tmp_path):
    _, path, digest = _bundle(tmp_path)
    result = replay(str(path), digest)
    assert result['status'] in ('verified', 'unresolved')
    payload = json.loads(path.read_text())
    payload['phi_hex'][0] = (0.25).hex()
    path.write_text(json.dumps(payload, sort_keys=True, indent=2))
    with pytest.raises(ValueError, match='file hash mismatch'):
        replay(str(path), digest)


def test_bundle_rejects_payload_tampering(tmp_path):
    _, path, _ = _bundle(tmp_path)
    payload = json.loads(path.read_text())
    payload['certificate']['sign'] *= -1
    path.write_text(json.dumps(payload, sort_keys=True, indent=2))
    with pytest.raises(ValueError, match='payload hash mismatch'):
        replay(str(path), sha256(path))
