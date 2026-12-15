# CD-GAUGE: When a Dynamical Generator Is Not a Flow

**Xinheng Huang · Xiaoyang Tian (corresponding author) · Xinyue Wu · Haoxuan Hu · Hanyu Liu · Shangze Li**

[AAAI 2027 paper](CameraReady/Huang.pdf) · [Extended paper](arXiv/main.pdf) · [Experiments](experiments/README.md) · [Downloads](https://github.com/hxh2002/cd-gauge/releases/tag/v1.0.0)

This repository contains the papers, code and data for **CD-GAUGE** (AAAI 2027). We study when a continuous physical system can reproduce the final state of a numerical simulation for every input.

Consider two clocks whose hands tend to move together. In smooth continuous motion, a small gap can shrink without closing in finite time. A single numerical step can close the gap exactly or reverse the order of the hands. Different inputs can then have the same future. CD-GAUGE tests whether the map from initial to final states can arise from a smooth flow. We apply it to the released Un-0 oscillator networks.

## Downloads

| Package | Contents | Source tree |
| --- | --- | --- |
| [AAAI LaTeX](https://github.com/hxh2002/cd-gauge/releases/download/v1.0.0/Huang.zip) | Seven content pages and two pages of back matter. Five figures, AAAI styles and bibliography. [Compiled PDF](CameraReady/Huang.pdf) | [CameraReady](CameraReady) |
| [arXiv LaTeX](https://github.com/hxh2002/cd-gauge/releases/download/v1.0.0/CD-GAUGE-arXiv-source.zip) | Twenty-page IEEEtran preprint with eight figures, proofs and additional experiments. [Compiled PDF](arXiv/main.pdf) | [arXiv](arXiv) |
| [Experiment archive](https://github.com/hxh2002/cd-gauge/releases/download/v1.0.0/AAAI2027-experiments.zip) | Programs, tests, paired arrays for three seeds, model inputs, stored results, figures and environment specifications | [experiments](experiments) |

The [release checksums](https://github.com/hxh2002/cd-gauge/releases/download/v1.0.0/SHA256SUMS) cover all three packages and both PDFs. The Git repository contains the same source trees and all six raw terminal and decoded archives. A clone is sufficient for the offline checks after dependencies are installed.

## Main results

- **When inputs meet.** A single pattern of eight driving angles certifies collisions for all ten classes at all three dense Un-0 widths. The first-meeting argument counts distinct partners by the step at which they join a reference trajectory.
- **How close a device can get.** A continuous right inverse would choose a starting state continuously for each requested endpoint. We measure the smallest achievable worst-case error. At width 1024 every smooth flow on the same phases incurs a worst-case error of at least 0.024 radians relative to ten-step Euler, measured jointly over the eight driving angles.
- **Why 219 matters.** For the fixed dense n1024 checkpoint over one time unit, every class map can be realized by smooth time-dependent dynamics on the same variables exactly when Euler takes at least 219 equal steps. At 218, class 7 still has a collision. Each class can have its own realizing field. That field may differ from the learned one.
- **What reaches the image.** With 3,000 paired starts, replacing the released solver with adaptive integration changes Clean-FID by +4.487 and Recall@5 by −0.08338. These are measurements of decoded images. The geometric results concern the internal state.

[Scope and proofs](experiments/docs/RESEARCH.md) · [Evidence by claim](experiments/docs/EVIDENCE.md) · [Primary sources](experiments/docs/SOURCES.md) · [External controls](experiments/docs/CONTROLS.md)

## Reproduce the results

For the main experiments use Python 3.12 and the [installation guide](experiments/README.md). Two quick checks use only the Python standard library.

~~~sh
python3.12 experiments/cdgauge_v6/charts.py
python3.12 experiments/cdgauge_v6/patterns.py
~~~

After installing the experiment environment, run the following commands at the repository root.

~~~sh
make -C experiments theory
make audit
make -C experiments tests
make -C experiments smoke
~~~

The [experiment guide](experiments/README.md) separates checks on archived data from fresh generation, feature evaluation and solver sweeps. The optional KOD and AKOrN controls include the available summaries and adapters. The original self-trained weights for those two controls were unavailable.

## Build the manuscripts

The two source archives are independent. Extract one into an empty directory and use the matching commands below with a full TeX Live installation. The AAAI package includes the unmodified 2027.2 style and bibliography style from the [Author Kit](https://aaai.org/authorkit27/). The two-column preprint uses the installed IEEEtran class and bibliography style. The reference builds used TeX Live 2026.

~~~sh
# In CameraReady or the extracted Huang.zip
pdflatex Huang && bibtex Huang && pdflatex Huang && pdflatex Huang

# In arXiv or the extracted preprint source package
pdflatex main && bibtex main && pdflatex main && pdflatex main
~~~

Both ZIPs include the generated bibliography, so a reader can also run pdfLaTeX three times without BibTeX. Each compiled PDF is distributed separately.

### Verify the release

Use Python 3.12 with PyMuPDF installed. Run these commands from the repository root.

~~~sh
make papers
make release
make verify
~~~

The build runs in temporary directories. It checks the text and rendering of all 29 pages, the author email, fonts, bibliography and the AAAI page split. The release contains two source ZIPs, two PDFs, the experiment ZIP and SHA256SUMS. The verifier rebuilds from the ZIP files with fresh bibliographies and checks every experiment file against its SHA-256 digest.

Run `make figures` to regenerate five conference figures and eight preprint figures under `experiments/work/figures/`. The [figure guide](experiments/README.md#rebuilding-the-figures) lists the plotting environment and panel layouts.

## Citation and software license

For the scientific results, cite Huang, Tian, Wu, Hu, Liu and Li, *CD-GAUGE: When a Dynamical Generator Is Not a Flow*, AAAI 2027. For an exact reproduction, record the [software release](https://github.com/hxh2002/cd-gauge/releases/tag/v1.0.0) or commit as well. [CITATION.cff](CITATION.cff) provides both citations.

The [MIT license](LICENSE) covers the contributors' original software, including the experiment, verification, plotting, build and packaging code. You may reuse this code for research or commercial purposes under its terms. Keep the copyright and permission notices with copies or substantial portions of the software.

The papers, LaTeX sources, AAAI templates, figures, datasets, model weights, parameter extracts and recorded outputs are outside this software license. Third-party code retains its own license. Check the [component notices](experiments/THIRD_PARTY.md) before redistributing any bundled material.

## Data and attribution

The Un-0 weights and their parameter extracts are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [third-party notices](experiments/THIRD_PARTY.md) for software, models and datasets. Larger checkpoints, raw training images and the Inception feature extractor are optional downloads with pinned checksums.
