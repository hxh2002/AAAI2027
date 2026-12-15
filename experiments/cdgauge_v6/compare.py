"""Compare independent generation with decoded v5, reusing features only for identical RGB bytes."""

from pathlib import Path
from quality import api, inputs, KEYS, features, metric, check, INCEP
from core import HERE
import numpy as np, hashlib, sys, json


def main(root, fresh, weight, cache, out):
    out.mkdir(parents=True, exist_ok=True)
    a = list(inputs(root))
    b = list(inputs(fresh))
    lookup = {}
    report = {}
    q = json.loads((HERE / "data/quality.json").read_bytes())
    stats = (
        weight if root.is_file() else root / "inputs/quality_cache"
    ) / api.CIFAR10_STATS_FILENAME
    check(api.sha256_file(stats) == q["per_seed"][0]["reference_stats_sha256"], "stats")
    st = np.load(stats)
    mu, S = st["mu"], st["sigma"]
    mdl = weight / api.INCEPTION_FILENAME
    check(api.sha256_file(mdl) == INCEP, "Inception")
    net = api.load_inception(mdl)
    key = lambda x: hashlib.sha256(x.tobytes()).digest()
    baseline = json.loads((cache / "metrics.json").read_bytes())
    for k in KEYS:
        x = np.concatenate([z[k] for z in a])
        check(key(x).hex() == baseline[k]["source_pixels_sha256"], "source pixels")
        feats = np.load(cache / (k + ".npy"))
        check(abs(metric(feats, mu, S) - baseline[k]["fid"]) < 1e-6, "base features")
        lookup.update({key(p): v for p, v in zip(x, feats)})
    for k in KEYS:
        x = np.concatenate([z[k] for z in a])
        y = np.concatenate([z[k] for z in b])
        ix = [i for i, v in enumerate(y) if key(v) not in lookup]
        print(k, "new images needing features", len(ix), flush=True)
        if ix:
            lookup.update({key(y[i]): f for i, f in zip(ix, features(y[ix], net, "cpu"))})
        X = np.stack([lookup[key(v)] for v in y])
        np.save(out / (k + ".npy"), X)
        v = dict(
            channels_changed=int((x != y).sum()),
            images_changed=int((x != y).any((1, 2, 3)).sum()),
            max_uint8_error=int(abs(x.astype(int) - y).max()),
            clean_fid=metric(X, mu, S),
            sha256=key(y).hex(),
        )
        report[k] = v
        print(v, flush=True)
        (out / "replay.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
