"""Compute per-example comparisons. Pick the first pair per class before viewing pixels."""

import json, sys, hashlib
from pathlib import Path
import numpy as np
from quality import inputs, KEYS
from core import HERE, check


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    q = json.loads((HERE / "data/quality.json").read_bytes())
    rows = []
    tbl = []
    step = []
    blocks = []
    for j, (a, record) in enumerate(zip(inputs(root), q["per_seed"])):
        path = root / str(record["seed"])
        if not path.is_dir():
            path = root / "runs" / record["run_id"] / "e4"
        z = np.load(path / "e4_terminal_states.npz", allow_pickle=False)
        check(
            np.array_equal(
                z["initial_native_lifted"][:, -8:],
                np.fromfile(HERE / "phases.f32", dtype="<f4").reshape(3, 1000, 8)[j],
            ),
            "inputs",
        )
        if j == 0:
            np.savez_compressed(out / "examples.npz", **{k: a[k][::100] for k in KEYS})
        for t, (l, r) in enumerate([(0, 2), (1, 2), (2, 3), (0, 1)]):
            L, R = KEYS[l], KEYS[r]
            delta = z[L] - z[R]
            w = np.arctan2(np.sin(delta), np.cos(delta))
            pix = abs(a[L].astype(int) - a[R].astype(int))
            rows.append(
                dict(
                    seed=record["seed"],
                    left=L,
                    right=R,
                    lift_rms=float(np.sqrt(np.mean(delta**2))),
                    wrapped_rms=float(np.sqrt(np.mean(w**2))),
                    mae=float(pix.mean()),
                    same=int((pix.max((1, 2, 3)) == 0).sum()),
                )
            )
            if not t:
                u, v = z[L].astype("d"), z[R].astype("d")
                lift = u - v
                main = lift[:, :-8]
                delta_rel = main - main.mean(1, keepdims=True)
                wrap = lambda h: np.arctan2(np.sin(h), np.cos(h))
                rms = lambda h: np.sqrt(np.mean(h * h, axis=1))
                blocks.append(
                    np.column_stack(
                        [
                            np.repeat(record["seed"], 1000),
                            np.repeat(np.arange(10), 100),
                            np.tile(np.arange(100), 10),
                            rms(wrap(main)),
                            rms(wrap(lift[:, -8:])),
                            rms(wrap(delta_rel)),
                            np.sqrt(np.sum(wrap(lift[:, -8:]) ** 2, axis=1)),
                            pix.mean((1, 2, 3)),
                        ]
                    )
                )
                tbl.extend(np.column_stack([np.sqrt(np.mean(w * w, axis=1)), pix.mean((1, 2, 3))]))
        step.append(record["quality_point_estimates"])
    np.savetxt(
        out / "blocks.csv",
        np.vstack(blocks),
        fmt=["%d"] * 3 + ["%.12f"] * 5,
        delimiter=",",
        comments="",
        header="seed,class,within,main_rms,conditioning_rms,relative_main_rms,conditioning_l2,rgb_mae",
    )
    np.savetxt(
        out / "distances.csv", tbl, fmt="%.9f", delimiter=",", header="wrapped_phase_rms,pixel_mae"
    )
    (out / "diagnostics.json").write_text(json.dumps(rows, indent=2))
    print("quantiles", np.quantile(tbl, [0.1, 0.5, 0.9], axis=0))
    print("archive per-seed", step)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
