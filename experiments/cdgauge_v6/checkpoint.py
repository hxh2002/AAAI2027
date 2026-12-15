"""Check tensor names, layouts and configuration against the pinned Un-0 model."""

import argparse, json, hashlib, zipfile
from pathlib import Path
from core import HERE, PINS, check, load


def inspect(n, folder):
    import torch

    load(n, folder)
    p = folder / ("cifar10_n" + n + ".pt")
    data = torch.load(p, map_location="cpu", weights_only=True)
    cfg = data["config"]
    expected = dict(
        n_oscillators=int(n),
        n_conditional_oscillators=8,
        relativization="mean_relative",
        solver="euler",
        num_steps=10,
    )
    for k, v in expected.items():
        check(cfg[k] == v, k)
    check(cfg.get("parameterization", "standard") == "standard", "scale")
    m = {k.replace("_orig_mod.", ""): v for k, v in data["model"].items()}
    dims = int(n)
    ss = [
        ("omega", (1, dims)),
        ("K", (dims, dims)),
        ("omega_cond", (1, 8)),
        ("K_cond", (8, 8)),
        ("K_drive", (10, dims, 8)),
    ]
    result = {}
    with zipfile.ZipFile(p) as f:
        for idx, (key, shape) in enumerate(ss):
            y = m["dynamics." + key]
            check(tuple(y.shape) == shape and y.dtype == torch.float32, key)
            raw = y.numpy().astype("<f4", copy=False).tobytes()
            check(raw == f.read("final/data/" + str(idx)), key + " storage mismatch")
            result[key] = {"shape": list(shape), "sha256": hashlib.sha256(raw).hexdigest()}
    return dict(sha256=PINS[n], config=expected, parameterization="standard", tensors=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=HERE / "weights")
    p.add_argument("--all-widths", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            {w: inspect(w, a.folder) for w in (list(PINS) if a.all_widths else ["1024"])}, indent=2
        )
    )
