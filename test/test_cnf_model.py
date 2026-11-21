"""
Tests of cnf_model.py: log-determinant, inverse, and density learned from a conditional
Gaussian.
"""

import math

import pytest
import torch
import torch.nn as nn

from cnf_model import ConditionalRealNVP


def _randomize(flow: nn.Module, scale: float = 0.3) -> None:
    """Assign random values to all the parameters. At initialization, every coupling is
    the identity.
    """
    with torch.no_grad():
        for p in flow.parameters():
            p.copy_(torch.randn_like(p) * scale)


def test_log_det_matches_autograd_jacobian():
    """The accumulated log|det J| must equal the log-determinant of the autograd Jacobian
    of x -> z.
    """
    torch.manual_seed(0)
    dim, context_dim = 4, 2
    flow = ConditionalRealNVP(dim, context_dim, n_layers=4, hidden_dim=32).double()
    _randomize(flow)
    flow.eval()

    worst = 0.0
    for _ in range(8):
        x = torch.randn(1, dim, dtype=torch.float64)
        c = torch.randn(1, context_dim, dtype=torch.float64)
        _, log_det = flow(x, c)
        jac = torch.autograd.functional.jacobian(lambda v: flow(v, c)[0].squeeze(0), x)
        numeric = torch.linalg.slogdet(jac.reshape(dim, dim))[1]
        worst = max(worst, abs(float(log_det.detach()) - float(numeric.detach())))
    assert worst < 1e-8


@torch.no_grad()
def test_inverse_round_trip():
    """Round trips x -> z -> x and z -> x -> z.

    The initialization scale is moderate. A deep stack with large random weights is
    ill-conditioned, and its inverse then loses every significant digit in float64.
    """
    torch.manual_seed(0)
    dim, context_dim = 19, 3
    flow = ConditionalRealNVP(dim, context_dim, n_layers=8).double()
    _randomize(flow, 0.05)
    flow.eval()

    x = torch.randn(256, dim, dtype=torch.float64)
    c = torch.randn(256, context_dim, dtype=torch.float64)
    z, _ = flow(x, c)
    assert float((flow.inverse(z, c) - x).abs().max()) < 1e-8

    z0 = torch.randn(256, dim, dtype=torch.float64)
    z1, _ = flow(flow.inverse(z0, c), c)
    assert float((z1 - z0).abs().max()) < 1e-8


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_learns_known_density(seed):
    """The flow is fitted to a conditional Gaussian, and its log_prob and samples are
    compared with the closed-form ones.
    """
    torch.manual_seed(seed)
    dim, context_dim, steps = 3, 1, 4000

    def true_params(c):
        mean = torch.cat([c, torch.sin(3 * c), -0.5 * c], dim=-1)
        std = torch.cat([0.3 + 0.2 * c**2, 0.5 * torch.ones_like(c), 0.2 * torch.ones_like(c)], dim=-1)
        return mean, std

    def draw(n):
        c = torch.rand(n, context_dim) * 2 - 1
        mean, std = true_params(c)
        return mean + std * torch.randn(n, dim), c

    def true_log_prob(x, c):
        mean, std = true_params(c)
        return (-0.5 * ((x - mean) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)).sum(dim=-1)

    flow = ConditionalRealNVP(dim, context_dim, n_layers=6, hidden_dim=64)
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x, c = draw(512)
        loss = -flow.log_prob(x, c).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()

    flow.eval()
    with torch.no_grad():
        x, c = draw(8192)
        gap = flow.log_prob(x, c) - true_log_prob(x, c)
        # Sample moments at five fixed contexts.
        c_fixed = torch.linspace(-0.9, 0.9, 5).unsqueeze(-1)
        samples = flow.sample(c_fixed, n_samples=40000)
        _, std_true = true_params(c_fixed)
        # Round trip of the trained flow.
        z, _ = flow(x, c)
        roundtrip = float((flow.inverse(z, c) - x).abs().max())

    assert float((gap**2).mean().sqrt()) < 0.06
    assert float((samples.std(dim=1) - std_true).abs().max()) < 0.02
    assert roundtrip < 1e-4
