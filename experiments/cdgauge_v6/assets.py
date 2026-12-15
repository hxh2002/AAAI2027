"""Download only explicitly requested, digest-pinned public artifacts. Python 3.10+."""

from pathlib import Path
import argparse, os, sys, hashlib, tarfile, shutil, tempfile
from urllib.request import urlopen
from core import PINS, check

HF = "https://huggingface.co/un-ai/Un-0/resolve/8b2f34a8d4ad2b0610ffe84835ae0d0855180d35/"


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    return h.hexdigest()


def fetch(folder, name, url, pin):
    dest = folder / name
    folder.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        check(digest(dest) == pin, "existing file hash differs: " + name)
    else:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            tmp = Path(f.name)
            try:
                with urlopen(url, timeout=180) as src:
                    shutil.copyfileobj(src, f)
                f.flush()
                check(digest(tmp) == pin, "download hash differs: " + name)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
        os.replace(tmp, dest)
    print("verified", dest)
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--all-widths", action="store_true")
    p.add_argument("--metrics", action="store_true")
    p.add_argument("--training-images", action="store_true")
    a = p.parse_args()
    d = a.directory
    for n in PINS if a.all_widths else ["1024"]:
        file = "cifar10_n" + n + ".pt"
        fetch(d, file, HF + file, PINS[n])
    if a.metrics:
        name = "inception-2015-12-05.pt"
        fetch(
            d,
            name,
            "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/" + name,
            "f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4",
        )
        name = "cifar10_clean_train_32.npz"
        fetch(
            d,
            name,
            "https://www.cs.cmu.edu/~clean-fid/stats/" + name,
            "a7b9763a8316c2b03997d92ee9c3900588b563326521fba05373f16e179b0fb9",
        )
    if a.training_images:
        file = fetch(
            d,
            "cifar10.tgz",
            "https://s3.amazonaws.com/fast-ai-sample/cifar10.tgz",
            "c47812bd9e6a0f0a09f56719f20edb3d513e42462ce55e2b45ce7f9be1da5d59",
        )
        count = 0
        with tarfile.open(file) as z:
            for m in z:
                f = Path(m.name)
                if not (
                    m.isfile()
                    and len(f.parts) == 4
                    and f.parts[:2] == ("cifar10", "train")
                    and f.suffix == ".png"
                    and ".." not in f.parts
                ):
                    continue
                dest = d / f
                check(dest.resolve().is_relative_to(d.resolve()), "reference path")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.extractfile(m) as src:
                    if dest.exists():
                        check(dest.read_bytes() == src.read(), "existing reference differs")
                    else:
                        with dest.open("xb") as out:
                            shutil.copyfileobj(src, out)
                count += 1
        check(count == 50000, "reference extraction")


if __name__ == "__main__":
    main()
