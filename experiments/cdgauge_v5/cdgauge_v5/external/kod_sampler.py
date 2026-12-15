"""Full-state Jacobian audit of the KOD sampler on a frozen-noise lift.

Object
------
``OrientationDiffusion.sample`` draws a fresh ``w ~ N(0, I)`` at every step, so
the released routine is a stochastic kernel, not a map.  Freezing the noise
sequence and the initial state turns it into a deterministic map

    Phi: x_0 -> x_99,     x_{i+1} = x_i - c_i d_c(x_i) + n_i^2 s(x_i, i) + n_i w_i,

where ``d_c`` is the mean-field Kuramoto coupling and ``s`` the projected score.
The frozen noise is independent of ``x``, so it only selects the trajectory
along which the Jacobian is evaluated; it changes no derivative.

Lift
----
``modules.UNet.forward`` consumes ``cat([cos x, sin x])``, the score is
projected by ``angle_space``, and the coupling term uses ``sin`` of the phases
and of the mean resultant direction.  All of them are ``2*pi``-periodic in
``x``, so the displacement is periodic and bounded and ``Phi`` is an identity
lift on ``T^3072``: proper, of degree one.  The audit therefore drops
``phase_modulate`` and works on the lifted ``R^3072``; the wrapped trajectory is
compared with it step by step.

Evidence level
--------------
Float arithmetic on a *self-trained* reproduction of the official script (the
release ships no checkpoint and no ``patch_ae``/``two_dim``).  Determinant signs
are not interval certificates.
"""

import sys

import numpy as np

from pathlib import Path
DEFAULT_REPO = str(Path(__file__).resolve().parents[3]/'external/OrientationDiffusion')
DEFAULT_SHIM = str(Path(__file__).resolve().parents[3]/'cdgauge_v5/vendor/kod_shim')
STATE = (3, 32, 32)


def import_upstream(repo, shim):
    """Import the released modules with the documented import-only shim."""
    import torch  # noqa: F401

    for path in (str(shim), str(repo)):
        if path not in sys.path:
            sys.path.insert(0, path)
    import modules  # noqa: PLC0415 - released package, path prepared above
    import train_orientation_diffusion as training  # noqa: PLC0415

    return modules, training


def dtype_faithful_forward(self, x, t):
    """``modules.UNet.forward`` with the time embedding following ``x.dtype``.

    The released body casts the timestep with ``.type(torch.float)``, which makes
    a float64 audit impossible (float64 conv weights against a float32
    embedding).  In the released float32 path this body is bit-identical to the
    original; the test suite checks that before the float64 path is trusted.
    """
    t = t.unsqueeze(-1).to(x.dtype)
    t = self.pos_encoding(t, self.time_dim)
    import torch  # noqa: PLC0415 - local import keeps the module torch-optional at import time

    x = torch.cat([x.cos(), x.sin()], dim=1)
    x1 = self.inc(x)
    x2 = self.down1(x1, t)
    x2 = self.sa1(x2)
    x3 = self.down2(x2, t)
    x3 = self.sa2(x3)
    x4 = self.down3(x3, t)
    x4 = self.sa3(x4)
    x4 = self.bot1(x4)
    x4 = self.bot2(x4)
    x4 = self.bot3(x4)
    x = self.up1(x4, x3, t)
    x = self.sa4(x)
    x = self.up2(x, x2, t)
    x = self.sa5(x)
    x = self.up3(x, x1, t)
    x = self.sa6(x)
    return self.outc(x)


class FrozenSampler:
    """Deterministic 99-step map obtained by freezing the sampler noise."""

    def __init__(self, model, diffusion, angle_space, device, dtype):
        self.model = model
        self.angle_space = angle_space
        self.device = device
        self.dtype = dtype
        self.coupling = diffusion.coupling_st.to(device=device, dtype=dtype)
        self.noise = diffusion.noise_st.to(device=device, dtype=dtype)
        self.steps = int(diffusion.noise_steps)

    def displacement(self, x):
        import torch

        phases = torch.complex(x.cos(), x.sin())
        mean_phase = torch.mean(phases, dim=[1, 2, 3], keepdim=True)
        order_phase = torch.atan2(mean_phase.imag, mean_phase.real)
        order_parameter = torch.sqrt(mean_phase.imag ** 2 + mean_phase.real ** 2)
        return order_parameter * torch.sin(order_phase - x) + 1.5 * torch.sin(-x), order_parameter

    def step(self, x, index, noise, coupling_scale=1.0, score_scale=1.0, noise_scale=1.0):
        import torch

        coupling, _ = self.displacement(x)
        raw = self.model(x, torch.tensor([index], device=x.device))
        score = self.angle_space(raw, x)
        return (x
                - coupling_scale * self.coupling[index] * coupling
                + score_scale * self.noise[index] ** 2 * score
                + noise_scale * self.noise[index] * noise)

    def indices(self, coarsen=1):
        """Released order is ``range(99, 0, -1)``; ``coarsen=k`` keeps every k-th."""
        order = list(range(self.steps - 1, 0, -1))
        return order[::coarsen]

    def trajectory(self, x0, noises, coarsen=1, wrap=False):
        import torch

        x = x0.clone()
        states = [x]
        for index, noise in zip(self.indices(coarsen), noises):
            x = self.step(x, index, noise, coupling_scale=coarsen, score_scale=coarsen,
                          noise_scale=float(np.sqrt(coarsen)))
            if wrap:
                x = (x + np.pi) % (2 * np.pi) - np.pi
            states.append(x)
        return states

    def step_jacobian(self, x, index, noise, chunk_size=None, coarsen=1):
        import torch

        def single(flat):
            state = flat.reshape(STATE).unsqueeze(0)
            return self.step(state, index, noise, coupling_scale=coarsen, score_scale=coarsen,
                             noise_scale=float(np.sqrt(coarsen))).reshape(-1)

        return torch.func.jacrev(single, chunk_size=chunk_size)(x.reshape(-1))
