"""RealNVP normalizing flow, the two KL losses, training, and the defensive mixture."""
import math
import numpy as np
import torch
import torch.nn as nn
import bg

torch.set_default_dtype(torch.float64)


def log_normal(z, sigma=1.0):
    """log N(z; 0, sigma^2 I), summed over components."""
    d = z.shape[1]
    return -0.5 * (z**2).sum(1) / sigma**2 - d * math.log(sigma) - 0.5 * d * math.log(2 * math.pi)


class Coupling(nn.Module):
    """Affine coupling. Components with mask 1 pass through and condition the others:
    u -> u * exp(s) + t, where s and t vanish on the masked components."""

    def __init__(self, mask, hidden=32, smax=2.0):
        super().__init__()
        d = len(mask)
        self.register_buffer('m', mask)
        self.smax = smax
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 2 * d))
        nn.init.zeros_(self.net[-1].weight)  # the layer starts as the identity
        nn.init.zeros_(self.net[-1].bias)

    def st(self, u):
        s, t = self.net(u * self.m).chunk(2, 1)
        s = self.smax * torch.tanh(s / self.smax)  # soft clamp of the log-scale
        return s * (1 - self.m), t * (1 - self.m)

    def forward(self, u):
        s, t = self.st(u)
        return u * torch.exp(s) + t, s.sum(1)

    def inverse(self, v):
        s, t = self.st(v)  # v * m = u * m, so s and t are the same as in forward
        return (v - t) * torch.exp(-s), -s.sum(1)


class Flow(nn.Module):
    """r = f(z) with z ~ N(0, I). Masks alternate between the components."""

    def __init__(self, dim=2, nlayers=8, hidden=32):
        super().__init__()
        self.dim = dim
        masks = [torch.tensor([float((i + k) % 2) for i in range(dim)]) for k in range(nlayers)]
        self.layers = nn.ModuleList(Coupling(m, hidden) for m in masks)

    def forward(self, z):
        """z -> r and log|det dr/dz|."""
        ld = torch.zeros(len(z))
        for layer in self.layers:
            z, d = layer(z)
            ld = ld + d
        return z, ld

    def inverse(self, r):
        """r -> z and log|det dz/dr|."""
        ld = torch.zeros(len(r))
        for layer in reversed(self.layers):
            r, d = layer.inverse(r)
            ld = ld + d
        return r, ld

    def sample(self, n):
        """n samples r and their exact log q(r)."""
        z = torch.randn(n, self.dim)
        r, ld = self(z)
        return r, log_normal(z) - ld

    def log_q(self, r):
        z, ld = self.inverse(r)
        return log_normal(z) + ld


# ------------------------------------------------------------------ losses and training
def ml_loss(flow, data):
    """Forward KL up to a constant: -E_data[log q]."""
    return -flow.log_q(data).mean()


def kl_loss(flow, n, beta=1.0):
    """Reverse KL up to ln Z: E_q[beta E + log q] = beta F_q >= -ln Z."""
    r, lq = flow.sample(n)
    return (beta * bg.energy(r) + lq).mean()


def train(flow, steps, data=None, w_ml=0.0, w_kl=0.0, beta=1.0, batch=512, lr=2e-3, seed=0, log_every=25):
    """Adam with cosine decay on w_ml * ML + w_kl * KL. Returns rows (step, ML loss, KL loss)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(flow.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist = []
    for it in range(steps):
        ml = ml_loss(flow, data[torch.randint(len(data), (batch,))]) if w_ml else torch.zeros(())
        kl = kl_loss(flow, batch, beta) if w_kl else torch.zeros(())
        loss = w_ml * ml + w_kl * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % log_every == 0 or it == steps - 1:
            hist.append((it, ml.item(), kl.item()))
    return np.array(hist)


# ------------------------------------------------------------------ sampling, mixture, grid
def mix_log_q(flow, r, eps, sigma0=2.0):
    """log of (1 - eps) q_flow + eps N(0, sigma0^2 I)."""
    return torch.logaddexp(math.log(1 - eps) + flow.log_q(r), math.log(eps) + log_normal(r, sigma0))


@torch.no_grad()
def reweight(flow, n, beta=1.0, eps=0.0, sigma0=2.0, seed=1):
    """n samples from the flow (eps = 0) or from the defensive mixture, and their log weights."""
    torch.manual_seed(seed)
    r, lq = flow.sample(n)
    if eps:
        broad = torch.rand(n) < eps
        r[broad] = sigma0 * torch.randn(int(broad.sum()), flow.dim)
        lq = mix_log_q(flow, r, eps, sigma0)
    return r.numpy(), (-beta * bg.energy(r) - lq).numpy()


@torch.no_grad()
def log_q_on(flow, R, eps=0.0, sigma0=2.0, chunk=200_000):
    """log q (or the mixture's) at many points, in chunks."""
    f = (lambda r: mix_log_q(flow, r, eps, sigma0)) if eps else flow.log_q
    return torch.cat([f(R[i:i + chunk]) for i in range(0, len(R), chunk)]).numpy()
