"""Cross-check the three archived official input bundles against the quality runs.
Run with the path to cdgauge_v5. Requires NumPy. Reads, never writes, the repository.
"""

import hashlib, json, numpy as np, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(t):
    if not t:
        raise ValueError("frozen input mismatch")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ah(a):
    return sha(f"{a.dtype.str}:{a.shape}:".encode() + a.tobytes())


pin = [
    "80cd7c6181b74535aaf0b20bed4e7b17dfd0db6760b743e9809c6d2f1a6fe779",
    "f24d74d0c506116800d4693a70af6b8ec0bf0e0fac592f1c0dd33604665ae7ff",
    "1501d405d5e82a3fd6cf2f47234abce91aea47974d4182940196955493a4c270",
]


def main():
    path = Path(sys.argv[1])
    q = json.loads((path / "inputs/quality_cache/e4_quality_aggregate_3x1000.json").read_bytes())
    rows = []
    require(len(q["per_seed"]) == 3)
    for i, v in enumerate(q["per_seed"]):
        seed = 20261025 + i
        d = path / "inputs" / ("e4_official_1000" + ("" if i == 0 else "_seed" + str(seed)))
        man = json.loads((d / "manifest.json").read_bytes())
        par = (d / "parameters.json").read_bytes()
        require(sha(par) == man["parameters_sha256"] and json.loads(par) == man["parameters"])
        require(man["parameters"]["seed"] == v["seed"] == seed)
        a = []
        for j in range(10):
            f = d / f"states_class{j:02d}.npy"
            h = man["files"][f.name]
            require(sha(f.read_bytes()) == h["sha256"])
            u = np.load(f, allow_pickle=False)
            require(ah(u) == h["array_sha256"] and u.shape == (100, 1032) and u.dtype.str == "<f4")
            a.append(u)
        A = np.concatenate(a)
        require(ah(A) == man["array_sha256"] == pin[i])
        f = path / "runs" / v["run_id"] / "e4" / "e4_terminal_states.npz"
        z = np.load(f, allow_pickle=False)
        require(
            np.array_equal(A, z["initial_native_lifted"])
            and np.array_equal(np.repeat(np.arange(10), 100), z["classes"])
        )
        rows.append(A[:, -8:])
        print(seed, v["run_id"], ah(A), "1000 identical rows, labels match")
    data = np.concatenate(rows).tobytes()
    print("3000 x 8 contiguous little-endian binary32:", sha(data))
    f = ROOT / "phases.f32"
    if f.exists():
        require(data == f.read_bytes())
    else:
        f.write_bytes(data)


if __name__ == "__main__":
    main()
