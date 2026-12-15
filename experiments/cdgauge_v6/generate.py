"""Regenerate the four solver arms from the n1024 checkpoint and CPU RNG."""

import os, sys, json, argparse, hashlib
from pathlib import Path
from core import check, load, HERE
import numpy as np

sys.path.insert(0, str(HERE.parent / "cdgauge_v5"))
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["CDGAUGE_OFFICIAL_ROOT"] = str(HERE)
from cdgauge_v5.core import extract_checkpoint, load_official
from cdgauge_v5.e4 import run_e4
from extract import ah, pin


def setup(folder):
    load("1024", folder)
    fn = Path(folder) / "cifar10_n1024.pt"
    model, _, _ = load_official(fn)
    field, meta = extract_checkpoint(fn)
    check(
        meta["official_model_sha256"]
        == "3a20fad13dac8d3fb214935120462c1ef8e1150c7ffe25f96cf33da000a5b25d",
        "reference implementation",
    )
    check(set(meta["scales_hex"].values()) == {float(1).hex()}, "scale")
    return model, field


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights")
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, choices=range(20261025, 20261028))
    a = p.parse_args()
    model, field = setup(a.weights)
    for i, s in enumerate(range(20261025, 20261028)):
        if a.seed and s != a.seed:
            continue
        print("starting", s, flush=True)
        with torch.no_grad():
            x = model._sample_initial_state(
                1000,
                device=torch.device("cpu"),
                dtype=torch.float32,
                generator=torch.Generator().manual_seed(s),
            ).numpy()
        check(ah(x) == pin[i], "native generator mismatch")
        labels = np.repeat(np.arange(10), 100)
        if a.smoke:
            x, labels = x[:2], labels[:2]
        r = run_e4(model, field, x, labels, a.out / str(s), decode=True)
        check(r["reference_status"] == "numerically_converged", "tight tolerance comparison")
        print(s, r["reference_status"], len(x), r["decoder"]["artifact"]["sha256"], flush=True)
        if a.smoke:
            break


if __name__ == "__main__":
    main()
