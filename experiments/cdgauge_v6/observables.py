"""Readout diagnostics from the three fixed batches. No integration or feature extraction."""

import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from core import HERE, check


def summarize(folder):
    z = np.loadtxt(folder / "blocks.csv", delimiter=",", skiprows=1)
    val = np.loadtxt(folder / "distances.csv", delimiter=",")
    check(z.shape == (3000, 8) and val.shape == (3000, 2), "paired records")
    check(np.allclose(z[:, -1], val[:, 1], rtol=0, atol=1e-8), "image ordering")
    check(np.allclose(z[:, 6], np.sqrt(8) * z[:, 4]), "torus distance")
    check(
        np.allclose(val[:, 0] ** 2, (1024 * z[:, 3] ** 2 + 8 * z[:, 4] ** 2) / 1032, atol=1e-7),
        "state components",
    )
    with open(HERE / "results/signs.csv") as f:
        rows = [r for r in list(csv.reader(f))[1:] if r[0] == "1024"]
    check(np.array_equal(np.array([r[1:4] for r in rows], dtype=int), z[:, :3]), "sign index")
    hits = np.array([int(r[5]) for r in rows])
    d = {
        "total": len(rows),
        "step_hits": int(hits.sum()),
        "mean_partner_bound": float((hits + np.array([int(r[6]) for r in rows])).mean()),
    }
    for name, v in zip(
        ("state", "main", "conditioning", "relative_main", "conditioning_l2", "rgb"),
        [val[:, 0], *z.T[3:]],
    ):
        d[name] = {
            "p10_median_p90": np.quantile(v, [0.1, 0.5, 0.9]).tolist(),
            "spearman_rgb": float(spearmanr(v, z[:, -1]).statistic),
            "within_seed": [
                float(spearmanr(v[z[:, 0] == s], z[z[:, 0] == s, -1]).statistic)
                for s in np.unique(z[:, 0])
            ],
        }
    order = np.argsort(val[:, 0], kind="stable").reshape(10, -1)
    d["state_deciles"] = [
        dict(
            n=int(len(idx)),
            phase_median=float(np.median(val[idx, 0])),
            rgb_p10_median_p90=np.quantile(val[idx, 1], [0.1, 0.5, 0.9]).tolist(),
        )
        for idx in order
    ]
    return d


if __name__ == "__main__":
    print(
        json.dumps(
            summarize(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"), indent=2
        )
    )
