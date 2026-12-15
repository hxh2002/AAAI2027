"""Build the two standalone papers and (optionally) the platform-specific release archives."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse, re, subprocess, shutil, hashlib, tempfile
import fitz

ROOT = Path(__file__).resolve().parent
# Exact files from the AAAI-27 Author Kit, template 2027.2.
KIT = {
    "sty": "01990f8d3716f8e39c5b28a7478f3ac6e28630d1161de6105a7217f5e7f60e43",
    "bst": "5db7765ba99de5c1e4686f9b3940a0add9c5e702f2164514462bec130ccb6e3c",
}


def check(b, msg):
    if not b:
        raise RuntimeError(msg)


def inputs(path, stem):
    pre = stem == "main"
    src = (path / (stem + ".tex")).read_text()
    files = [stem + ".tex", "references.bib", stem + ".bbl"]
    if pre:
        check(
            "]{IEEEtran}" in src and r"\bibliographystyle{IEEEtran}" in src,
            "preprint format",
        )
    else:
        for suffix, digest in KIT.items():
            name = "aaai2027." + suffix
            check(
                hashlib.sha256((path / name).read_bytes()).hexdigest() == digest, name
            )
            files.append(name)
    figures = sorted(
        set(re.findall(r"\\includegraphics(?:\[.*?\])?\{(Figures/[^}]+)\}", src))
    )
    check(len(figures) == (8 if pre else 5), "unexpected figure list")
    return files + figures


def compile_paper(path, stem):
    latex = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", stem + ".tex"]
    for cmd in [latex, ["bibtex", stem], latex, latex, latex]:
        r = subprocess.run(
            cmd, cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        check(not r.returncode, r.stdout[-2048:].decode(errors="replace"))
    log = (path / (stem + ".log")).read_text(errors="replace")
    for flag in (
        "Overfull ",
        "undefined",
        "Missing character:",
        "Label(s) may have changed",
    ):
        check(flag not in log, f"{stem} TeX log contains {flag}")


def compare_paper(published, rebuilt, stem):
    pre = stem == "main"
    repository = "https://github.com/hxh2002/cd-gauge"
    email = "xinheng.huang@cityu-dg.edu.cn"
    with fitz.open(published) as ref, fitz.open(rebuilt) as doc:
        check(len(ref) == len(doc) == (20 if pre else 9), "unexpected length")
        for i, (a, b) in enumerate(zip(ref, doc), start=1):
            check(a.get_text() == b.get_text(), f"{stem} text changed on page {i}")
            check(
                a.get_pixmap().digest == b.get_pixmap().digest,
                f"{stem} rendering changed on page {i}",
            )
            check("??" not in b.get_text(), f"unresolved reference on page {i}")
            for font in b.get_fonts(full=True):
                check(
                    font[2] == "Type1" and doc.extract_font(font[0])[3],
                    "unexpected font",
                )
        text = " ".join(" ".join(p.get_text() for p in doc).split())
        check(
            doc[0].get_text().splitlines()[0]
            == "CD-GAUGE: When a Dynamical Generator Is Not a Flow",
            "title",
        )
        check(email in doc[0].get_text(), "first author's email")
        for term in (
            "2025QN12L157",
            "Xiaoyang Tian",
            "Corresponding author",
            "Projected Terminal Error",
            "First-Meeting Multiplicity",
        ):
            check(term in text, term)
        for paper in (ref, doc):
            page = paper[16 if pre else 7]
            check(repository in page.get_text(), "repository URL")
            if pre:
                check(
                    any(link.get("uri") == repository for link in page.get_links()),
                    "repository link",
                )
        if pre:
            for paper in (ref, doc):
                check(
                    any(
                        link.get("uri") == "mailto:" + email
                        for link in paper[0].get_links()
                    ),
                    "mail link",
                )
        else:
            check(not any(p.get_links() for p in doc), "unexpected link")
            check("Conclusion" in doc[6].get_text(), "conclusion misplaced")
            check(
                doc[7].get_text().startswith("Ethical Statement"), "technical overflow"
            )
            check(
                "2025QN12L157" in doc[7].get_text()
                and "References" in doc[7].get_text(),
                "back matter",
            )
        print(stem, len(doc), "pages, identical text and rendering")


def build(path, stem, release):
    files = inputs(path, stem)
    # Compile in isolation. Preserve the approved PDF bytes, including PDF metadata.
    with tempfile.TemporaryDirectory() as tmp:
        here = Path(tmp)
        for name in files:
            if name.endswith(".bbl"):
                continue
            (here / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path / name, here / name)
        compile_paper(here, stem)
        pdf = stem + ".pdf"
        compare_paper(path / pdf, here / pdf, stem)
        bbl = stem + ".bbl"
        check(
            (here / bbl).read_bytes() == (path / bbl).read_bytes(),
            "outdated bibliography",
        )
    if release:
        target = ROOT / "release"
        target.mkdir(exist_ok=True)
        name = target / ("CD-GAUGE-arXiv-source.zip" if stem == "main" else "Huang.zip")
        with ZipFile(name, "w", compression=ZIP_DEFLATED, compresslevel=9) as z:
            for f in files:
                z.write(path / f, f)
        print(name.name, name.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", action="store_true")
    a = p.parse_args()
    build(ROOT / "CameraReady", "Huang", a.release)
    build(ROOT / "arXiv", "main", a.release)
