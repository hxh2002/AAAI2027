# Model files

The bundled Un-0 CIFAR-10 n1024 checkpoint is unchanged. It comes from [Unconventional AI](https://huggingface.co/un-ai/Un-0/tree/8b2f34a8d4ad2b0610ffe84835ae0d0855180d35) and uses [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The n2048 and n4096 extracts in params.json use the same terms. Run make widths from the experiments directory to fetch those complete checkpoints and compare them to the embedded tensors. Model and asset digests are checked before deserialization.

The included Clean-FID [CIFAR-10 training statistics](https://www.cs.cmu.edu/~clean-fid/stats/cifar10_clean_train_32.npz) are numerical summaries used by quality.py. The raw training images and the Inception feature extractor are separate downloads.
