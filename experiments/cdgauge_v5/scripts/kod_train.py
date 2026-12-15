"""Launch the upstream KOD training loop without its hardcoded paths.

``train_orientation_diffusion.launch`` fixes ``dataset_path='/home/'`` and
``run_name='OrientationCIFAR10'``.  This driver keeps the official loop (same
``train_dsm``, same optimiser, EMA, loss and sampling cadence) and only supplies
the namespace, so provenance stays traceable.  The two modules the release never
shipped are provided by an import-only shim on ``PYTHONPATH``; it exports no
symbols, so any real use fails loudly instead of silently substituting code.

Usage:
    python scripts/kod_train.py --dataset-path /path/to/cifar --epochs 1 --run-name kod_smoke
"""

import argparse
import hashlib
import os
import sys

# CIFAR-10 materialised from the local HuggingFace mirror by
# scripts/kod_cifar_from_hf_cache.py; the upstream Toronto host runs at tens of
# KB/s here.  The integrity check below still validates real hashes, it just
# checks the materialised files instead of the tarball md5.
CIFAR_MANIFEST = {
    'batches.meta': '25a5f7c060ba97d596364de966810c4103385025c29e9920f494f2f6a6c4d845',
    'data_batch_1': 'f15e8109fbfa79c7cedafe8a0e38a5ea9894a24c33ce3a0c6461534867055438',
    'data_batch_2': '7729b255d7f68f969188bc5e1820981276e13d20b22094ac72ad6629bece61ee',
    'data_batch_3': '2085bf3daa17b538515f11a1d69669cbdac0294c37add7e4a63cd3cb746a42f6',
    'data_batch_4': 'c3481526d068971be8815909ce921e2d7fa84bad26139443ac74398bf30bc48c',
    'data_batch_5': 'ec294ed9aded08d779ad8f7f04e6a8948c98f2d02f80f5a938850737ff70e3fd',
    'test_batch': 'cf1418e41384e1644750c9476def17145f82945b541261435b242547f90433c8',
}


def patch_cifar_integrity():
    import torchvision

    def check(self):
        for name, digest in CIFAR_MANIFEST.items():
            path = os.path.join(self.root, self.base_folder, name)
            if not os.path.exists(path):
                return False
            if hashlib.sha256(open(path, 'rb').read()).hexdigest() != digest:
                return False
        return True

    torchvision.datasets.CIFAR10._check_integrity = check
    torchvision.datasets.CIFAR10.download = lambda self: None
    # _load_meta has its own md5 check against the canonical tarball entry; the
    # sha256 manifest above is the authority here.
    import torchvision.datasets.cifar as cifar
    cifar.check_integrity = lambda *args, **kwargs: True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', default='external/OrientationDiffusion')
    parser.add_argument('--shim', default='cdgauge_v5/vendor/kod_shim')
    parser.add_argument('--run-name', default='kod_cifar')
    parser.add_argument('--dataset-path', required=True)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--amp', action='store_true',
                        help='bf16 autocast around UNet.forward only (loss stays fp32)')
    parser.add_argument('--compile', action='store_true', help='torch.compile the UNet')
    args = parser.parse_args()

    args.repo, args.shim, args.dataset_path = map(os.path.abspath, (args.repo, args.shim, args.dataset_path))
    sys.path.insert(0, args.shim)
    os.chdir(args.repo)
    sys.path.insert(0, args.repo)

    patch_cifar_integrity()

    import torch
    import modules
    import train_orientation_diffusion as upstream

    if args.amp:
        # Class-level patch so the EMA copy inherits it and state_dict keys stay
        # unchanged; the loss and the score target are computed outside autocast.
        released_forward = modules.UNet.forward

        def amp_forward(self, x, t):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return released_forward(self, x, t)

        modules.UNet.forward = amp_forward

    if args.compile:
        released_init = modules.UNet.__init__

        def compiled_init(self, *init_args, **init_kwargs):
            released_init(self, *init_args, **init_kwargs)
            self.forward = torch.compile(self.forward)

        modules.UNet.__init__ = compiled_init

    if args.amp or args.compile:
        print(f'ACCELERATION amp={args.amp} compile={args.compile} '
              f'(deviation from the released fp32 eager script)', flush=True)

    namespace = argparse.Namespace(
        run_name=args.run_name,
        dataset_name='cifar',
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=32,
        patch_size=8,
        dataset_path=args.dataset_path,
        device=args.device,
        lr=args.lr,
    )
    upstream.train_dsm(namespace)


if __name__ == '__main__':
    main()
