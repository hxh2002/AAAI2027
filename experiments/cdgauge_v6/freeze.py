"""Rebuild small inputs from the repository snapshot, excluding private machine paths."""

from core import HERE, check, PINS
import numpy as np, json, sys, hashlib, re
from pathlib import Path
from collections import Counter


def run(root):
    path = HERE / "data"
    v = root / "cdgauge_v5"
    runs = v / "runs"
    get = lambda p: json.loads(p.read_bytes())
    r = get(runs / "20261025T155905Z-094184e97130/result.json")["collision_search"][
        "canonical_probe"
    ]
    a = r["success"]
    x = np.array([a["canonical_state_a"], a["canonical_state_b"]], dtype="<f8")
    check(x.shape == (2, 1032) and a["class_id"] == 4, "E5 type")
    (path / "pair.f64").write_bytes(x.tobytes())
    signs = []
    seed = np.empty((10, 16, 1032))
    seen = set()
    for key in ["20261024T185621Z-e79e6388c1ca", "20261024T193753Z-ffbe111bb0a7"]:
        for r in get(runs / key / "result.json")["scan"]:
            if not r["track"].startswith("B"):
                continue
            check(not r["nonfinite"] and r["sign"] and r["factor_sign"], "invalid scan")
            c, j = r["class_id"], r["sample_id"]
            id = r["state_sha256"]
            if r["trajectory_step"] == 0 and (c, j) not in seen:
                y = np.load(
                    root / "cdgauge_v2/runs/g0_states/latest/raw/states" / (id + ".npy"),
                    allow_pickle=False,
                )
                check(hashlib.sha256(y.tobytes()).hexdigest() == id, "bad E2 initial")
                seed[c, j] = y
                seen.add((c, j))
            if not r["trajectory_step"]:
                check(hashlib.sha256(seed[c, j].tobytes()).hexdigest() == id, "input order")
            signs.append(
                [
                    r["solver"] == "rk4",
                    r["num_steps"],
                    c,
                    j,
                    r["trajectory_step"],
                    r["sign"],
                    r["factor_sign"],
                ]
            )
    check(len(seen) == 160 and len(signs) == 48800, "E2 count")
    np.savez_compressed(path / "sweep.npz", states=seed, rows=np.array(signs, dtype="i1"))
    cs = []
    for p in sorted(runs.glob("*/certificates/*-class*.json")):
        x = get(p)
        n = next(n for n, h in PINS.items() if h == x["checkpoint_sha256"])
        cs.append(dict(width=n, source=p.name, h=x["h_hex"], phase=x["phi_hex"]))
    check(len(cs) == 20, "E3 count")
    (path / "legacy.json").write_text(json.dumps(cs, indent=2))
    q = get(v / "inputs/quality_cache/e4_quality_aggregate_3x1000.json")
    (path / "quality.json").write_text(
        re.sub(r"/home/[^/]+/", "~/", re.sub(r"/home/[^/]+/projects/fat/", "", json.dumps(q, indent=2)))
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
