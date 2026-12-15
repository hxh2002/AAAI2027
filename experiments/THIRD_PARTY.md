# Software, model and data notices

The [project MIT license](LICENSE) covers the contributors' original software, including the experiment drivers, tests, verifiers and plotting scripts. The following materials keep their own terms. The project software license does not cover the manuscripts, figures, datasets, model weights, extracted tensors or recorded outputs.

## Included third-party software

| Location | Source | Notice to retain |
| --- | --- | --- |
| `others/Un-0/` | [Un-0 reference implementation](https://github.com/unconv-ai/Un-0) | [MIT, Unconventional, Inc.](others/Un-0/LICENSE) |
| `cdgauge_v6/un0/` | CPU sampler based on the Un-0 implementation | [MIT, Unconventional, Inc.](cdgauge_v6/un0/LICENSE) |
| `external/OT-Flow/` | [OT-Flow source snapshot](https://github.com/EmoryMLIP/OT-Flow/tree/4d66618e2a2f4d8e8ce080cf1b3c769c78b2590d) | [MIT, EmoryMLIP](external/OT-Flow/LICENSE) |

The optional [external controls](docs/CONTROLS.md) describe how to obtain the KOD and AKOrN code separately. Those upstream projects and the packages installed from the requirements files retain their own terms.

## Models and datasets

- **Un-0.** [Unconventional AI's checkpoints](https://huggingface.co/un-ai/Un-0/tree/8b2f34a8d4ad2b0610ffe84835ae0d0855180d35) and the parameter extracts are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The n1024 checkpoint is unchanged. Each small extract retains two conditioning tensors from one checkpoint, encoded as hexadecimal little-endian binary32 values. The larger checkpoints are separate downloads. Unconventional AI does not endorse this audit.
- **CIFAR-10.** Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, University of Toronto, 2009, Chapter 3. The [dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) identifies the creators as Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. The archive includes the [Clean-FID](https://github.com/GaParmar/clean-fid) numerical reference for the training split. The training images and the Inception network distributed for [StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch) are separate downloads with pinned digests.
- **MiniBooNE.** Byron Roe, [MiniBooNE particle identification](https://doi.org/10.24432/C5QC87), UCI Machine Learning Repository, 2005. [UCI](https://archive.ics.uci.edu/dataset/199/miniboone+particle+identification) distributes the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The external control uses the preprocessed array from OT-Flow at `external/OT-Flow/data/miniboone/data.npy` and the pretrained checkpoint supplied by OT-Flow. We use the files as provided by that project.

## Experimental records

The authors preserved [records](docs/EVIDENCE.md) from their earlier CD-GAUGE study at revision `7fa56f14452c4809e8abbdc7b0e45e416b43f4af`. The updated code adds integer verifiers and analyses. The RGB arrays contain generated images. See the [source guide](docs/SOURCES.md) for the release revisions and evaluation protocols.
