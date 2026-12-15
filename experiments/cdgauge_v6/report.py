"""Aggregate the fixed records into portable tables without running a solver."""

from pathlib import Path
import argparse, csv, json, hashlib
import numpy as np
from core import HERE, PINS, check
from observables import summarize
from sweep import summary
from checks import stats
from quality import inputs, KEYS


def export(folder, name, rows):
    rows = list(rows)
    with (folder / (name + ".csv")).open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    r = HERE / "results"
    d = HERE / "data"
    read = lambda x: json.loads(x.read_bytes())
    records = read(d / "quality.json")
    metrics = records["point_estimates"]
    replay = read(r / "fid_regenerated.json")
    rgb = read(r / "fid_from_archived_pixels.json")
    a = list(inputs(d / "pixels.npz"))
    check(len(a) == 3, "batches")
    b = records["bootstrap"]["comparisons"]["factory_euler10_minus_field_fp64_dopri5"]
    draws = {k: -np.asarray(b[k]["draws"]) for k in ["fid", "recall_at_5"]}
    check(all(len(x) == 200 for x in draws.values()), "resamples")
    stats()
    export(
        out,
        "paired_resamples",
        ({"draw": j, **{k: v[j] for k, v in draws.items()}} for j in range(200)),
    )
    quality = []
    for k in KEYS:
        m = metrics[k]
        check(
            m["samples"] == 3000
            and abs(m["fid"] - rgb[k]["fid"]) < 1e-5
            and abs(m["fid"] - replay[k]["clean_fid"]) < 0.001,
            k,
        )
        quality.append(
            dict(
                solver=k,
                n=m["samples"],
                clean_fid=m["fid"],
                recall_at_5=m["recall_at_5"],
                fid_from_pixels=rgb[k]["fid"],
                fid_independent_cpu=replay[k]["clean_fid"],
                changed_images=replay[k]["images_changed"],
                changed_channels=replay[k]["channels_changed"],
            )
        )
    export(out, "quality", quality)
    comp = []
    for key, values in draws.items():
        l, u = np.quantile(values, [0.025, 0.975])
        comp.append(
            dict(
                metric=key,
                adaptive_minus_factory=metrics[KEYS[2]][key] - metrics[KEYS[0]][key],
                p025=l,
                p975=u,
            )
        )
    export(out, "paired_effects", comp)
    with open(r / "signs.csv") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 9000, "path count")
    paths = []
    hist = []
    for n in PINS:
        selected = [x for x in rows if x["width"] == n]
        steps = np.array([list(x["step_1_to_10_negative"]) for x in selected], dtype=int)
        total = steps.sum(1)
        extra = np.array([int(x["additional_chart"]) for x in selected])
        check(
            steps.shape == (3000, 10)
            and np.array_equal(total, [int(x["hit_count"]) for x in selected]),
            "path counts",
        )
        check(np.all((steps == 0) | (steps == 1)) and not np.any(total * extra), "bits")
        for m in range(1, 11):
            v = steps[:, :m].sum(1)
            paths.append(
                dict(
                    width=n,
                    steps=m,
                    negative_single=steps[:, m - 1].sum(),
                    any_reversal=(v > 0).sum(),
                    negative_prefix=(v % 2).sum(),
                    extra_inverse=extra.sum() if m == 10 else 0,
                )
            )
        hist.extend(
            dict(width=n, reversals=j, inputs=c)
            for j, c in enumerate(np.bincount(total, minlength=11))
        )
    export(out, "prefix", paths)
    export(out, "multiplicity", hist)
    export(out, "class_bounds", read(r / "boundary.json")["classes"])
    sweep = summary(np.load(d / "sweep.npz", allow_pickle=False)["rows"])
    check(sweep == read(r / "sweep.json"), "stored signs")
    export(out, "solver_sweep", sweep)
    vals = summarize(r)
    export(
        out,
        "observables",
        [
            dict(
                block=name,
                p10=v["p10_median_p90"][0],
                median=v["p10_median_p90"][1],
                p90=v["p10_median_p90"][2],
                spearman_rgb=v["spearman_rgb"],
            )
            for name, v in vals.items()
            if isinstance(v, dict)
        ],
    )
    print("Verified all four RGB arrays and exported tables to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
