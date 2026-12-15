"""Import shim for the ``patch_ae`` module that the KOD release never shipped.

``train_orientation_diffusion.py`` does ``from patch_ae import *`` at module
level, so the missing file blocks the import of the CIFAR training path even
though no symbol from it is referenced anywhere in the repository (see the
source audit in ``cdgauge_v5.external.kod``).  This module deliberately exports
nothing: if the training path ever touches a name that was supposed to come
from ``patch_ae``, the run fails with ``NameError`` instead of silently using a
reimplementation.

This file lives outside the upstream checkout and is injected via ``PYTHONPATH``
only.  It is recorded as a harness intervention, not as a recovered module.
"""

__all__ = []
