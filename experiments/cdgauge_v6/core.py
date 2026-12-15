"""Pinned factor extracts, exact integer/rational matrix operations. Python 3.10+."""

from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
from zipfile import ZipFile
import json, struct

HERE = Path(__file__).resolve().parent
I = range(8)
PINS = {
    "1024": "c334c3ceeefba2ed19e17fd9111699d65cb06a9a3296acbf42f17fea5cd28530",
    "2048": "36b3bc7f95debebacf5b3855c4ebaaeaf632d3f207bbdbc05ae1b445b6b25193",
    "4096": "59ec01ee29bd18e714dbbb47fd35a8444a31180247f66647ed822bfb0212de0d",
}
T = 2**96


def check(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def fixed(buf):
    """Exact little-endian binary32 to scaled integer."""
    for (w,) in struct.iter_unpack("<I", buf):
        if w & 0x7FFFFFFF == 0:
            yield 0
            continue
        e = (w >> 23) & 255
        check(54 <= e < 255, "outside supported binary32 range")
        yield (-1 if w >> 31 else 1) * ((w & 8388607) | 8388608) * (1 << (e - 54))


def load(width, folder=None):
    raw = (HERE / "params.json").read_bytes()
    check(
        sha256(raw).hexdigest()
        == "88c0019190bb80bd7f49b4f9f3d4e9d6fa7087ba3026b3841dbbe6bd6a575d54",
        "params",
    )
    u, v = map(bytes.fromhex, json.loads(raw)[width])
    if folder:
        name = Path(folder) / ("cifar10_n" + width + ".pt")
        with name.open("rb") as f:
            h = sha256()
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
            check(h.hexdigest() == PINS[width], "checkpoint hash")
            with ZipFile(f) as z:
                check(z.read("final/byteorder") == b"little", "byte order")
                check(
                    u == z.read("final/data/2") and v == z.read("final/data/3"), "factor storages"
                )
    w, k = list(fixed(u)), list(fixed(v))
    check(len(w) == 8 and len(k) == 64, "dimension")
    K = [k[8 * i : 8 * i + 8] for i in I]
    check(all(K[i][i] == 0 for i in I), "self-coupling")
    check(max(sum(map(abs, r)) for r in K) < 17 * T and max(map(abs, w)) < 2 * T, "norm caps")
    return w, K


def initial():
    raw = (HERE / "phases.f32").read_bytes()
    check(
        sha256(raw).hexdigest()
        == "9c670de5552cf4edfa5b7e28049f123f9caf89abf80d4b2f954e4762cadbde7c",
        "E4 inputs",
    )
    x = list(fixed(raw))
    check(len(x) == 24000, "input dimensions")
    return [x[j : j + 8] for j in range(0, len(x), 8)]


def det(A, positive=False):
    """Bareiss determinant. In positive mode verify Sylvester leading minors."""
    B = [row[:] for row in A]
    last = sgn = 1
    for i in range(7):
        if positive:
            check(B[i][i] > 0, "nonpositive principal minor")
        if B[i][i] == 0:
            j = next((j for j in range(i + 1, 8) if B[j][i]), None)
            if j is None:
                return 0
            sgn = -sgn
            B[i], B[j] = B[j], B[i]
        p = B[i][i]
        for j in range(i + 1, 8):
            r = B[j]
            c = r[i]
            for k in range(i + 1, 8):
                r[k] = (r[k] * p - c * B[i][k]) // last
        last = p
    if positive:
        check(B[7][7] > 0, "nonpositive determinant")
    return sgn * B[7][7]


def check_min(A, sq):
    """Exact integer test for sigma_min(A)^2 > sq."""
    B = [[0] * 8 for i in I]
    for i in I:
        for j in range(i, 8):
            v = sum(r[i] * r[j] for r in A)
            B[i][j] = B[j][i] = v - (sq if i == j else 0)
    det(B, True)
