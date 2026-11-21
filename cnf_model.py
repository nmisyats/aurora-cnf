#!/usr/bin/env python3
"""
A generic conditional normalizing flow with affine couplings of the RealNVP type.

The flow learns a density p(x | c) over a vector x of fixed size, conditioned on a
context vector c.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _mlp(in_dim: int, out_dim: int, hidden_dim: int, n_hidden: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class ActNorm(nn.Module):
    """Per-dimension affine normalization. Its parameters are initialized from the first
    training batch, so that its output starts with zero mean and unit variance."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(dim))
        self.shift = nn.Parameter(torch.zeros(dim))
        # Use a buffer to save the initialized state
        self.register_buffer("initialized", torch.tensor(False))

    def _data_init(self, x: torch.Tensor) -> None:
        with torch.no_grad():
            std = x.std(dim=0).clamp_min(1e-6)
            self.log_scale.copy_(-torch.log(std))
            self.shift.copy_(-x.mean(dim=0) / std)
            self.initialized.fill_(True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training and not bool(self.initialized):
            self._data_init(x)
        z = x * torch.exp(self.log_scale) + self.shift
        log_det = self.log_scale.sum().expand(x.shape[0])
        return z, log_det

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.shift) * torch.exp(-self.log_scale)


class ConditionalAffineCoupling(nn.Module):
    """Affine coupling layer conditioned on an external context vector.

    `mask` is a 0/1 vector over the data dimensions. The input is copied for mask=1.
    These components, concatenated with the context, are fed into a
    multi-layer perceptron (MLP), which predicts the scale and the shift applied where
    mask == 0.
    """

    def __init__(
        self,
        dim: int,
        context_dim: int,
        mask: torch.Tensor,
        hidden_dim: int = 128,
        n_hidden: int = 2,
        log_scale_cap: float = 3.0,
    ) -> None:
        super().__init__()
        self.register_buffer("mask", mask.float())
        self.log_scale_cap = log_scale_cap
        self.net = _mlp(dim + context_dim, 2 * dim, hidden_dim, n_hidden)
        # Zeroing the last layer makes the coupling start as the identity.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _params(self, x: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([x * self.mask, context], dim=-1))
        log_scale, shift = h.chunk(2, dim=-1)
        # Bounding log_scale keeps exp() finite early in training.
        log_scale = self.log_scale_cap * torch.tanh(log_scale) * (1.0 - self.mask)
        shift = shift * (1.0 - self.mask)
        return log_scale, shift

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_scale, shift = self._params(x, context)
        z = x * torch.exp(log_scale) + shift
        return z, log_scale.sum(dim=-1)

    def inverse(self, z: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # The half which passes through is identical in x and z
        log_scale, shift = self._params(z, context)
        return (z - shift) * torch.exp(-log_scale)


class ConditionalRealNVP(nn.Module):
    """Stack of ActNorm layers and conditional affine couplings over a standard normal
    base distribution.

    The masks alternate between even and odd dimensions from one coupling to the next.
    """

    def __init__(
        self,
        dim: int,
        context_dim: int,
        n_layers: int = 8,
        hidden_dim: int = 128,
        n_hidden: int = 2,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.context_dim = context_dim

        parity = torch.arange(dim) % 2
        self.actnorms = nn.ModuleList(ActNorm(dim) for _ in range(n_layers))
        self.couplings = nn.ModuleList(
            ConditionalAffineCoupling(
                dim,
                context_dim,
                mask=(parity == (i % 2)).float(),
                hidden_dim=hidden_dim,
                n_hidden=n_hidden,
            )
            for i in range(n_layers)
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map x to z, and return z with the total log|det dz/dx| of each sample."""
        log_det = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for actnorm, coupling in zip(self.actnorms, self.couplings):
            x, ld = actnorm(x)
            log_det = log_det + ld
            x, ld = coupling(x, context)
            log_det = log_det + ld
        return x, log_det

    def inverse(self, z: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Map z to x with the exact inverse of forward."""
        for actnorm, coupling in zip(reversed(self.actnorms), reversed(self.couplings)):
            z = coupling.inverse(z, context)
            z = actnorm.inverse(z)
        return z

    def base_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        return -0.5 * (z**2 + math.log(2 * math.pi)).sum(dim=-1)

    def log_prob(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Return the exact log p(x | context) of each sample."""
        z, log_det = self.forward(x, context)
        return self.base_log_prob(z) + log_det

    @torch.no_grad()
    def sample(self, context: torch.Tensor, n_samples: int | None = None) -> torch.Tensor:
        """Draw samples from p(x | context).

        With `context` of shape (batch, context_dim) and n_samples=None, this method
        returns one sample per context row, with shape (batch, dim). With n_samples set,
        it returns n_samples samples for each row, with shape (batch, n_samples, dim).
        """
        was_training = self.training
        self.eval()
        try:
            if n_samples is None:
                z = torch.randn(context.shape[0], self.dim, device=context.device)
                return self.inverse(z, context)
            batch = context.shape[0]
            repeated = context.repeat_interleave(n_samples, dim=0)
            z = torch.randn(batch * n_samples, self.dim, device=context.device)
            return self.inverse(z, repeated).reshape(batch, n_samples, self.dim)
        finally:
            self.train(was_training)
