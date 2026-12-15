"""Export the checked historical arrays before computing scores."""

import sys, numpy as np
from pathlib import Path
from quality import inputs, KEYS
from core import HERE

if __name__ == "__main__":
    p = HERE / "data/pixels.npz"
    source = list(inputs(Path(sys.argv[1])))
    np.savez_compressed(p, **{k: np.concatenate([v[k] for v in source]) for k in KEYS})
    print("verified", len(list(inputs(p))), "batches")
