from functools import partial
from typing import *

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Normal
from compat import odeint, odeint_adjoint
from scfm import draw_count, matching_loss

from dataloader.dataloader_pinwheel import *
from utils import *
from models.nn import *

torch.set_printoptions(precision=3)

class GaussianPrior(nn.Module):
    def __init__(self, x_features: int, z_features: int, freqs: int=2, input_layer_norm=True, **kwargs):
        super().__init__()
        self.embx = nn.Sequential(
            nn.LayerNorm(x_features) if input_layer_norm else nn.Identity(),
            # nn.Tanh()
        )
        self.hyper =  nn.Sequential(
            MLP(x_features+2*freqs, z_features*2, **kwargs),
            # nn.LayerNorm(z_features*2)
            )
        self.z_features = z_features
        self.register_buffer('freqs', torch.arange(1, freqs + 1) * torch.pi)
        
    def forward(self, x:Tensor, t:Tensor=None, min_variance=1e-5):
        x = x.flatten(start_dim=1) if x.ndim >= 4 else x
        if t is None:
            t = x.new_tensor(0.)
        t = self.freqs * t[..., None]
        xemb = self.embx(x)
        temb = torch.cat((t.cos(), t.sin()), dim=-1)
        temb = temb.expand(*x.shape[:-1], -1)
        phi = self.hyper(torch.cat((temb, xemb), dim=-1))
        
        mu, log_sigma = phi.chunk(2, dim=-1)
        return Normal((mu), F.softplus(log_sigma)+min_variance)

    def rsample(self, x:Tensor,t:Tensor=None):
        dist = self(x, t)
        return dist.rsample()

    def sample(self, x:Tensor, t:Tensor=None):
        dist = self(x, t)
        return dist.sample()

    def log_prob(self, x:Tensor, z:Tensor, t:Tensor=None):
        dist = self(x, t)
        return dist.log_prob(z).sum(-1)





class CNF(nn.Module):
    def __init__(self, x_features: int, z_features: int, freqs: int = 2, hidden_dim=784, **kwargs):
        super().__init__()

        self.embx = nn.Linear(x_features, hidden_dim)
        self.fc1 = nn.Sequential(
            MLP(2 * freqs + hidden_dim + z_features, z_features, **kwargs),
        )
        self.register_buffer('freqs', torch.arange(1, freqs + 1) * torch.pi)

    def forward(self, t: Tensor, z: Tensor, x: Tensor) -> Tensor:
        t = self.freqs * t[..., None]
        temb = torch.cat((t.cos(), t.sin()), dim=-1)
        temb = temb.expand(*z.shape[:-1], -1)
        xemb = self.embx(x)
        out = self.fc1(torch.cat((z, temb, xemb), dim=-1))
        return -out

    def encode(self, x: Tensor) -> Tensor:
        t = torch.tensor([0.0, 1.0], device=x.device, dtype=x.dtype)
        return odeint(partial(self, x=x), x, t, atol=1e-8, rtol=1e-8)[-1]

    def decode(self, z: Tensor, x: Tensor, t=None) -> Tensor:
        if t is None:
            t = 0.
        # Keep sampled GPU times on device; float(t) synchronizes with the CPU.
        end = torch.as_tensor(t, device=x.device, dtype=z.dtype).detach().reshape(())
        t_span = torch.stack((torch.ones_like(end), end))
        return odeint_adjoint(
            partial(self, x=x), z, t_span,
            adjoint_params=tuple(self.parameters()),
            atol=1e-8, rtol=1e-8,
        )[-1]

    def log_prob(self, z: Tensor, x: Tensor, t, prior) -> Tensor:
        I = torch.eye(z.shape[-1], dtype=z.dtype, device=z.device)
        I = I.expand(*z.shape, z.shape[-1]).movedim(-1, 0)

        def augmented(t: Tensor, state):
            z, ladj = state
            with torch.enable_grad():
                z = z.requires_grad_(True)
                dz = self(t, z, x)
                jacobian = torch.autograd.grad(
                    dz, z, I, create_graph=True, is_grads_batched=True
                )[0]
            trace = torch.einsum('i...i', jacobian)
            return dz, trace * 1e-2

        ladj = torch.zeros_like(z[..., 0])
        start = torch.as_tensor(t, device=x.device, dtype=z.dtype).detach().reshape(())
        t_span = torch.stack((start, torch.ones_like(start)))
        zt, ladj = odeint(
            augmented, (z, ladj), t_span,
            atol=1e-8, rtol=1e-8,
        )
        priorlog = prior.log_prob(zt[-1]).sum(-1)
        return priorlog + ladj[-1] * 1e2
    

class FlowMatchingLoss(nn.Module):
    def __init__(self, vt: nn.Module, rt: nn.Module, prior, alpha=0.001, sig_min=1e-4, fixz=False, estimator="single", deterministic=False):
        super().__init__()

        self.vt = vt
        self.rt = rt
        self.prior = prior
        self.sig_min = sig_min
        self.alpha = alpha
        self.fixz = fixz
        self.estimator = estimator
        self.deterministic = deterministic
        draw_count(estimator)

    def forward(self, x: Tensor, times=None, source=None) -> Tensor:
        if times is not None:
            _t = times
        elif self.fixz:
            _t = torch.rand(len(x), device=x.device, dtype=x.dtype)
        else:
            _t = torch.rand(1, device=x.device, dtype=x.dtype)
        t = _t.reshape(-1, *([1] * (x.ndim - 1)))
        x0 = torch.randn_like(x) if source is None else source
        xt = (1 - t) * x + (self.sig_min + (1 - self.sig_min) * t) * x0
        ut = (1 - self.sig_min) * x0 - x

        latents, velocities = [], []
        for _ in range(draw_count(self.estimator)):
            if self.fixz:
                dist = self.rt.forward(xt, _t)
                zt = dist.mean if self.deterministic else dist.rsample()
            else:
                z0 = self.prior.sample((len(x),))
                zt = self.rt.decode(z0, xt, _t)
            latents.append(zt)
            velocities.append(self.vt(_t, xt, zt))
        fm_loss = matching_loss(velocities, ut, self.estimator)
        reg_loss = sum(z.square().mean() for z in latents) / len(latents)
        return fm_loss + self.alpha * reg_loss
