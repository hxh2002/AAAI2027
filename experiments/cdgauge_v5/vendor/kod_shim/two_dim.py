"""Import shim for the ``two_dim`` module that the KOD release never shipped.

``utils.py`` does ``from two_dim import two_dim_ds`` at module level, which
blocks every import of the training script.  The symbol is never referenced
outside that import line in the public checkout, so the shim only has to exist;
touching it raises immediately rather than substituting a reimplementation.
"""


def two_dim_ds(*args, **kwargs):
    raise NotImplementedError(
        'two_dim.two_dim_ds is absent from the KOD release; the CIFAR path must not call it'
    )
