"""Create an independent experiment archive using only the published input manifest."""
from pathlib import Path
import hashlib
import shutil
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "release"
EXPERIMENTS = ROOT / "experiments"
MANIFEST = EXPERIMENTS / "SHA256SUMS"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package():
    RELEASE.mkdir(exist_ok=True)
    output = RELEASE / "AAAI2027-experiments.zip"
    files = []
    for row in MANIFEST.read_text().splitlines():
        expected, name = row.split("  ", 1)
        path = EXPERIMENTS / name
        if not path.resolve().is_relative_to(EXPERIMENTS) or path.is_symlink():
            raise ValueError(name)
        if digest(path) != expected:
            raise ValueError("Changed experiment file: " + name)
        files.append(path)
    if len(set(files)) != len(files) or sum("runs" in p.relative_to(EXPERIMENTS).parts for p in files) != 6:
        raise ValueError("Check the input file inventory")
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for path in [MANIFEST, *files]:
            mode = ZIP_STORED if path.suffix in {".npz", ".jpg"} else ZIP_DEFLATED
            z.write(path, path.relative_to(ROOT).as_posix(), compress_type=mode)
    with ZipFile(output) as z:
        if z.testzip() is not None:
            raise RuntimeError("Experiment archive CRC check failed")
        print(output.name, len(z.infolist()), "files", output.stat().st_size, "bytes")
    preprint = RELEASE / "CD-GAUGE-arXiv.pdf"
    aaai = RELEASE / "Huang.pdf"
    shutil.copyfile(ROOT / "CameraReady/Huang.pdf", aaai)
    shutil.copyfile(ROOT / "arXiv/main.pdf", preprint)
    assets = [aaai, RELEASE / "Huang.zip", preprint,
              RELEASE / "CD-GAUGE-arXiv-source.zip", output]
    (RELEASE / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in assets))


if __name__ == "__main__":
    package()
