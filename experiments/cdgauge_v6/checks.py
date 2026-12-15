"""Independent dense diagnostics, measured E5 readouts and bootstrap records."""

from core import HERE, check
import numpy as np, json, hashlib, sys


def stats():
    q = json.loads((HERE / "data/quality.json").read_bytes())
    b = q["bootstrap"]
    rng = np.random.default_rng(20261028)
    h = hashlib.sha256()
    for _ in range(200):
        I = (100 * np.arange(30)[:, None] + rng.integers(100, size=(30, 100))).astype("<i8")
        h.update(I.tobytes())
    check(h.hexdigest() == b["resample_indices_sha256"], "stratified indices")
    r = b["comparisons"]["factory_euler10_minus_field_fp64_dopri5"]
    for key in ["fid", "recall_at_5"]:
        t = r[key]
        ends = np.quantile(t["draws"], [0.025, 0.975])
        check(np.allclose(ends, [t["ci_low"], t["ci_high"]], rtol=0, atol=1e-12), "percentiles")
        print(key, ends)


def dense(folder):
    from generate import setup
    from pair import inputs
    from cdgauge_v5.core import jacobian
    from cdgauge_v5.quality_e4 import decoded_to_uint8
    import torch
    from torchdiffeq import odeint

    model, f = setup(folder)
    K, D = f.K, f.K_drive
    R = np.max(abs(D).sum(2), 0) + abs(K).sum(1)
    print("numerical symmetric upper", np.linalg.eigvalsh(np.diag(R) - (K + K.T) * 0.5)[-1])
    sym = (K + K.T) / 2
    print(
        "symmetric eigenvalue min",
        np.linalg.eigvalsh(sym)[0],
        "max row squared",
        np.sum(sym**2, axis=1).max(),
    )
    # Independent floating diagnostic with exact K values and an unrounded tangent.
    d = abs(D).sum(2).max(0)
    best = 0.0
    for i in np.flatnonzero(R > 209):
        u = np.hypot(K[i], K)
        v = (
            u.sum(1)
            + np.abs(np.divide(K[i] * K, u, out=np.zeros_like(u), where=u > 0).sum(1))
            + d[i]
            + d
        )
        v[i] = 0
        best = max(best, v.max())
    print("unrounded pair bound", best)
    check(best < 357, "independent pair check")
    for c in range(10):
        i = np.argmax(abs(D[c]).sum(1) + abs(K).sum(1))
        x = np.pi * (np.r_[K[i], D[c, i]] < 0)
        J = jacobian(f, x, c)
        signs = [int(np.linalg.slogdet(np.eye(1032) + J / N)[0]) for N in [100, 214, 218, 219, 221]]
        check(signs == [-1, -1, (-1 if c == 7 else 1), 1, 1], "dense sign check")
        print("class", c, "signs at 100, 214, 218, 219, 221", *signs)
    with torch.inference_mode():
        z = torch.tensor(inputs(), dtype=torch.float32)
        drive = model._class_drive(torch.tensor([4, 4]))
        t = model._time_grid(z.device, z.dtype)
        y = odeint(
            lambda t, x: model.dynamics(x, t, drive),
            z,
            t,
            method="euler",
            options={"step_size": 0.1},
        )[-1]
        im = model.decoder(model.readout(y[:, :1024])).numpy()
        u = decoded_to_uint8(im)
        print("pair float max", np.max(abs(im[0] - im[1])), "uint8 unequal", np.sum(u[0] != u[1]))


if __name__ == "__main__":
    stats()
    if len(sys.argv) > 1:
        dense(sys.argv[1])
