"""Offline regression suite. Never writes the archived reference results."""

import argparse, csv, json, os, subprocess, sys, tempfile
from pathlib import Path
from core import HERE, PINS, check, load

R = HERE / "results"


def run(name, *args):
    print("Checking", name, *args, flush=True)
    data = subprocess.check_output(
        [sys.executable, str(HERE / (name + ".py")), *map(str, args)], cwd=HERE, text=True
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pure", action="store_true", help="standard library and factor extracts only")
    p.add_argument(
        "--all-weights", type=Path, help="directory with all three complete pinned checkpoints"
    )
    p.add_argument(
        "--torch",
        action="store_true",
        help="also check dense derivatives, readout and torch time grid",
    )
    a = p.parse_args()
    if a.pure and a.torch:
        p.error("choose --pure or --torch")
    if a.all_weights:
        for n in PINS:
            load(n, a.all_weights.resolve())
    for name in ("charts", "patterns", "population"):
        check(
            run(name).strip() == (R / (name + ".log")).read_text().strip(), name + " output differs"
        )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "signs.csv"
        out = run("paths", "--save", path)
        check(out.strip() == (R / "paths.log").read_text().strip(), "path results")
        check(path.read_bytes() == (R / "signs.csv").read_bytes(), "individual signs")
    grid = json.loads(run("grid", *(["--torch"] if a.torch else [])))
    check(grid == json.loads((R / "grid.json").read_bytes()), "grid")
    if not a.pure:
        folder = a.all_weights.resolve() if a.all_weights else HERE / "weights"
        p = json.loads(run("pair", folder))
        check(p["main_sum"] == 0 and p["winding_nonzero"] == 51 and p["cube"] == 3.5e-12, "pair")
        # threshold replays the large-N proof as well.
        check(json.loads(run("threshold")) == json.loads((R/"threshold.json").read_text()), "threshold")
        z = json.loads(run("boundary", folder))
        expected = json.loads((R / "boundary.json").read_bytes())
        check(
            z["classes"] == expected["classes"]
            and z["positive_from"] == 219
            and z["simultaneous"]["active"] == 287
            and z["simultaneous"]["pair_upper"] < 356.11
            and z["shift9_margin"] > 0.249
            and z["spd_residual_margin"] > 0.248,
            "boundary",
        )
        check(
            json.loads(run("sweep")) == json.loads((R / "sweep.json").read_bytes()), "sweep counts"
        )
        if a.torch:
            data = json.loads(
                run("checkpoint", folder, *(["--all-widths"] if a.all_weights else []))
            )
            stored = json.loads((R / "checkpoints.json").read_bytes())
            check(all(v == stored[n] for n, v in data.items()), "checkpoint configuration")
        run("crosscheck")
        run("checks", *([folder] if a.torch else []))
    print("PASS: all requested checks completed.", flush=True)


if __name__ == "__main__":
    main()
