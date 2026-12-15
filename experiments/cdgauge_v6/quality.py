"""Replay paired image-quality measurements. Source can be a v5 root or a fresh run."""

from pathlib import Path
import argparse, hashlib, sys, json, time
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "cdgauge_v5"))
from cdgauge_v5 import quality_e4 as api
from core import check

INCEP = "f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4"
KEYS = api.DECODED_PATHS


def features(arr, net, device, bs=48):
    import torch

    values = []
    with torch.inference_mode():
        for i in range(0, len(arr), bs):
            x = torch.from_numpy(api.preprocess_uint8_images(arr[i : i + bs])).to(device)
            values.append(net(x).cpu().numpy().astype("f"))
    return np.vstack(values)


def metric(x, mu, sigma):
    # Eigenvalues of the positive symmetric covariance sandwich.
    x = x.astype("d")
    l, v = np.linalg.eigh(sigma)
    H = (v * np.sqrt(np.maximum(l, 0))) @ v.T
    S = np.cov(x, rowvar=False)
    eig = np.linalg.eigvalsh(H @ S @ H)
    return float(
        np.sum((mu - x.mean(0)) ** 2)
        + np.trace(sigma)
        + np.trace(S)
        - 2 * np.sqrt(np.maximum(eig, 0)).sum()
    )


def inputs(root):
    if root.is_file() and root.suffix == ".npz":
        expected = json.loads((BASE / "results/fid_from_archived_pixels.json").read_bytes())
        with np.load(root, allow_pickle=False) as z:
            arrays = {k: z[k] for k in KEYS}
        for k, x in arrays.items():
            check(x.shape == (3000, 32, 32, 3) and x.dtype == np.uint8, "pixels shape")
            check(
                hashlib.sha256(x.tobytes()).hexdigest() == expected[k]["source_pixels_sha256"],
                "archived RGB bytes",
            )
        for i in range(3):
            yield {k: x[1000 * i : 1000 * (i + 1)] for k, x in arrays.items()}
        return
    q = json.loads((BASE / "data/quality.json").read_bytes())
    for seed in q["per_seed"]:
        folder = root / "runs" / seed["run_id"] / "e4"
        fresh = root / str(seed["seed"])
        if fresh.is_dir():
            folder = fresh
        p = folder / "e4_decoded_outputs.npz"
        if folder != fresh:
            check(api.sha256_file(p) == seed["decoded_npz"]["sha256"], "decoded archive")
        with np.load(p, allow_pickle=False) as z:
            check(np.array_equal(z["classes"], np.repeat(np.arange(10), 100)), "labels")
            yield {k: api.decoded_to_uint8(z[k]) for k in KEYS}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stats", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        help="Optional CIFAR-10 train image directory with class subfolders",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Paired stratified replicates with fixed references",
    )
    a = parser.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    stats = a.stats or a.source / "inputs/quality_cache" / api.CIFAR10_STATS_FILENAME
    q = json.loads((BASE / "data/quality.json").read_bytes())
    check(api.sha256_file(stats) == q["per_seed"][0]["reference_stats_sha256"], "reference stats")
    st = np.load(stats)
    mu, S = st["mu"], st["sigma"]
    model = a.weights / api.INCEPTION_FILENAME
    check(api.sha256_file(model) == INCEP, "Inception hash")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    net = api.load_inception(model, a.device)
    rows = list(inputs(a.source))
    cache = {}
    values = {}
    table = {}
    for k in (KEYS[0], KEYS[2], KEYS[1], KEYS[3]):
        arr = np.concatenate([s[k] for s in rows])
        dig = [hashlib.sha256(im.tobytes()).digest() for im in arr]
        ix = [i for i, h in enumerate(dig) if h not in cache]
        print(k, len(ix), "uncached images", time.ctime(), flush=True)
        for j in range(0, len(ix), a.batch * 10):
            I = ix[j : j + a.batch * 10]
            v = features(arr[I], net, a.device, a.batch)
            cache.update({dig[i]: x for i, x in zip(I, v)})
            print(k, j + len(I), time.ctime(), flush=True)
        x = values[k] = np.stack([cache[h] for h in dig])
        table[k] = {
            "fid": metric(x, mu, S),
            "source_pixels_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        }
        print(k, table[k], flush=True)
        np.save(a.output / (k + ".npy"), x)
        (a.output / "metrics.json").write_text(json.dumps(table, indent=2))
    if a.reference:
        from PIL import Image

        files = [f for c in api.CIFAR10_CLASSES for f in sorted((a.reference / c).glob("*.png"))]
        check(len(files) == 50000, "reference count")
        ref = []
        for j in range(0, len(files), 500):
            ims = np.stack([np.array(Image.open(f).convert("RGB")) for f in files[j : j + 500]])
            ref.append(features(ims, net, a.device, a.batch))
            print("reference", j + len(ims), flush=True)
        ref = np.concatenate(ref)
        np.save(a.output / "reference.npy", ref)
        for k, x in values.items():
            table[k]["recall_at_5"] = recall(x, ref)
            print(k, table[k], flush=True)
            (a.output / "metrics.json").write_text(json.dumps(table, indent=2))
        if a.bootstrap:
            replicate(values, ref, mu, S, a.bootstrap, a.device, a.output)
    elif a.bootstrap:
        raise ValueError("supply --reference for paired recall")


def distances(x, y):
    # fp64, squared Euclidean. Use a blocked GEMM for the full reference set.
    x = np.asarray(x, dtype="d")
    y = np.asarray(y, dtype="d")
    z = np.dot(x, y.T)
    check(np.isfinite(z).all(), "non-finite feature inner product")
    z *= -2
    z += np.sum(x * x, axis=1)[:, None]
    z += np.sum(y * y, axis=1)
    return np.maximum(z, 0, out=z)


def recall(x, ref):
    # Self at distance zero. Column 5 is the fifth other item even with ties.
    u = distances(x, x)
    np.fill_diagonal(u, 0.0)
    r = np.partition(u, 5, axis=1)[:, 5]
    return sum(
        np.any(distances(ref[j : j + 512], x) <= r, axis=1).sum() for j in range(0, len(ref), 512)
    ) / len(ref)


def replicate(values, ref, mu, S, B, device, out):
    from cdgauge_v5 import quality_aggregate as q, quality_bootstrap as boot
    import torch

    feature = {k: values[k] for k in (KEYS[0], KEYS[2])}
    context = boot.make_fid_context({"mu": mu, "sigma": S}, device=device)
    # Only radius comparisons are used, so squared distances suffice.
    D = {}
    A = {}
    for k, x in feature.items():
        D[k] = distances(x, x)
        np.fill_diagonal(D[k], 0.0)
        A[k] = torch.empty((30, len(ref), 100), device=device, dtype=torch.float64)
        for i in range(0, len(ref), 512):
            v = distances(ref[i : i + 512], x)
            A[k][:, i : i + len(v), :] = torch.from_numpy(
                v.reshape(len(v), 30, 100).transpose(1, 0, 2)
            ).to(device)
    b = q.run_bootstrap(feature, context, D, A, B, 20261028)
    check(b["successful_replicates"] == B, "bootstrap failure: " + str(b["failures"][:1]))
    idx = b["resample_indices_sha256"]
    if B == 200:
        check(
            idx
            == json.loads((BASE / "data/quality.json").read_bytes())["bootstrap"][
                "resample_indices_sha256"
            ],
            "index digest",
        )
    d = b["draws"]
    dif = np.column_stack([d[KEYS[2]][k] - d[KEYS[0]][k] for k in ("fid", "recall_at_5")])
    np.savetxt(
        out / "paired.csv",
        dif,
        delimiter=",",
        header="dopri5_minus_factory_fid,dopri5_minus_factory_recall",
    )
    summary = dict(
        B=B,
        seed=20261028,
        indices_sha256=idx,
        percentiles=np.quantile(dif, [0.025, 0.975], axis=0).tolist(),
    )
    (out / "bootstrap.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
