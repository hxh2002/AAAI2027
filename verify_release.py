"""Rebuild each released manuscript without its old PDF, BBL or AUX."""

import hashlib
import tempfile
from pathlib import Path
from zipfile import ZipFile
from build import inputs, compile_paper, compare_paper
from package_experiments import digest

ROOT = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def verify(stem, folder, name):
    src = ROOT / "release" / name
    pub = ROOT / folder / (stem + ".pdf")
    with tempfile.TemporaryDirectory() as temp:
        here = Path(temp)
        with ZipFile(src) as z:
            require(z.testzip() is None, "ZIP CRC")
            members = inputs(pub.parent, stem)
            require(sorted(z.namelist()) == sorted(members), "unexpected source files")
            for member in members:
                require(z.read(member) == (pub.parent / member).read_bytes(), member)
                if not member.endswith(".bbl"):
                    z.extract(member, here)
        compile_paper(here, stem)
        compare_paper(pub, here / pub.name, stem)
        require(
            (here / (stem + ".bbl")).read_bytes()
            == pub.with_suffix(".bbl").read_bytes(),
            "bibliography",
        )


if __name__ == "__main__":
    verify("Huang", "CameraReady", "Huang.zip")
    verify("main", "arXiv", "CD-GAUGE-arXiv-source.zip")

    release = ROOT / "release"
    hashes = (release / "SHA256SUMS").read_text().splitlines()
    require(len(hashes) == 5, "expected five release artifacts")
    for row in hashes:
        expected, name = row.split("  ", 1)
        require(digest(release / name) == expected, "release checksum " + name)
    for src, dst in [
        ("CameraReady/Huang.pdf", "Huang.pdf"),
        ("arXiv/main.pdf", "CD-GAUGE-arXiv.pdf"),
    ]:
        require(digest(ROOT / src) == digest(release / dst), "release PDF " + dst)
    with ZipFile(release / "AAAI2027-experiments.zip") as z:
        manifest = "experiments/SHA256SUMS"
        data = z.read(manifest)
        require(data == (ROOT / manifest).read_bytes(), "experiment inventory")
        rows = data.decode().splitlines()
        require(len(z.namelist()) == len(rows) + 1, "unexpected experiment files")
        for row in rows:
            expected, name = row.split("  ", 1)
            with z.open("experiments/" + name) as stream:
                h = hashlib.sha256()
                for block in iter(lambda: stream.read(1 << 20), b""):
                    h.update(block)
                require(h.hexdigest() == expected, name)
        print("Verified", len(rows), "experiment files and all five release assets")
