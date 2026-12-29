"""Small MLP baselines: VAE, autoencoder + latent FM, and data-space FM."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal, kl_divergence

from models.nn import MLP


class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_features):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = MLP(input_dim, 2 * latent_dim, hidden_features, fct=nn.SiLU())
        self.decoder = MLP(latent_dim, input_dim, hidden_features[::-1], fct=nn.SiLU())

    def encode(self, x):
        return self.encoder(x.flatten(1)).chunk(2, dim=-1)

    def forward(self, x):
        mean, log_var = self.encode(x)
        z = mean + torch.exp(.5 * log_var) * torch.randn_like(mean)
        return self.decoder(z), mean, log_var

    def loss(self, x):
        reconstruction, mean, log_var = self(x)
        # Unit-variance Gaussian decoder and a standard Gaussian latent prior.
        reconstruction_loss = .5 * ((reconstruction - x.flatten(1)).square()
                                    + math.log(2 * math.pi)).sum(-1).mean()
        kl = .5 * (mean.square() + log_var.exp() - 1 - log_var).sum(-1).mean()
        return reconstruction_loss + kl, reconstruction_loss, kl


class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_features):
        super().__init__()
        self.encoder = MLP(input_dim, latent_dim, hidden_features, fct=nn.SiLU())
        self.decoder = MLP(latent_dim, input_dim, hidden_features[::-1], fct=nn.SiLU())

    def forward(self, x):
        return self.decoder(self.encoder(x.flatten(1)))


class FlowMatching(nn.Module):
    def __init__(self, dim, hidden_features, activation='silu'):
        super().__init__()
        self.dim = dim
        fct = {'silu': nn.SiLU, 'tanh': nn.Tanh, 'softplus': nn.Softplus}[activation]()
        self.velocity = MLP(dim + 1, dim, hidden_features, fct=fct)

    def forward(self, x, t):
        t = torch.as_tensor(t, device=x.device, dtype=x.dtype).reshape(-1, 1)
        return self.velocity(torch.cat((x, t.expand(len(x), 1)), dim=-1))

    def loss(self, target):
        noise = torch.randn_like(target)
        t = torch.rand(len(target), 1, device=target.device, dtype=target.dtype)
        xt = (1 - t) * noise + t * target
        return (self(xt, t) - (target - noise)).square().mean()

    @torch.no_grad()
    def sample(self, n, steps=100):
        if steps < 1:
            raise ValueError('sample.steps must be positive')
        reference = next(self.parameters())
        x = torch.randn(n, self.dim, device=reference.device, dtype=reference.dtype)
        dt = 1. / steps
        # Fixed-step midpoint integration, from Gaussian noise at t=0 to data at t=1.
        for i in range(steps):
            t = i * dt
            midpoint = x + .5 * dt * self(x, t)
            x = x + dt * self(midpoint, t + .5 * dt)
        return x


class LatentFM(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_features, flow_hidden_features):
        super().__init__()
        self.autoencoder = Autoencoder(input_dim, latent_dim, hidden_features)
        self.flow = FlowMatching(latent_dim, flow_hidden_features)


class GaussianVAE(nn.Module):
    """Learned diagonal Gaussian encoder/decoder for the new paper reconstructions.

    The original fixed-unit-variance VAE above is retained for old checkpoints.
    """
    def __init__(self, input_dim, latent_dim, hidden_features, activation='softplus'):
        super().__init__()
        self.latent_dim = latent_dim
        fct = {'tanh': nn.Tanh, 'softplus': nn.Softplus}[activation]()
        self.encoder = MLP(input_dim, 2 * latent_dim, hidden_features, fct=fct)
        self.decoder = MLP(latent_dim, 2 * input_dim, hidden_features[::-1], fct=fct)

    def posterior(self, x):
        mean, raw_scale = self.encoder(x.flatten(1)).chunk(2, -1)
        return Normal(mean, F.softplus(raw_scale) + 1e-4)

    def observation(self, z):
        mean, raw_scale = self.decoder(z).chunk(2, -1)
        return Normal(mean, F.softplus(raw_scale) + 1e-4)

    def sample_prior(self, n):
        reference = next(self.parameters())
        return torch.randn(n, self.latent_dim, device=reference.device, dtype=reference.dtype)

    def forward(self, x):
        q = self.posterior(x)
        return self.observation(q.rsample()).rsample(), q.loc, q.scale

    def loss(self, x):
        q = self.posterior(x)
        z = q.rsample()
        reconstruction = -self.observation(z).log_prob(x.flatten(1)).sum(-1).mean()
        prior = Normal(torch.zeros_like(q.loc), torch.ones_like(q.scale))
        kl = kl_divergence(q, prior).sum(-1).mean()
        return reconstruction + kl, reconstruction, kl


class VampVAE(GaussianVAE):
    """VampPrior: a uniform mixture of q(z|u_k), with learned pseudo-inputs."""
    def __init__(self, input_dim, latent_dim, hidden_features, components=50, activation='softplus'):
        super().__init__(input_dim, latent_dim, hidden_features, activation)
        self.pseudo_inputs = nn.Parameter(torch.randn(components, input_dim) * .1)

    def prior_log_prob(self, z):
        components = self.posterior(self.pseudo_inputs)
        log_prob = components.log_prob(z[:, None]).sum(-1)
        return torch.logsumexp(log_prob, -1) - math.log(len(self.pseudo_inputs))

    def sample_prior(self, n):
        q = self.posterior(self.pseudo_inputs)
        ids = torch.randint(len(self.pseudo_inputs), (n,), device=q.loc.device)
        return Normal(q.loc[ids], q.scale[ids]).rsample()

    def loss(self, x):
        q = self.posterior(x)
        z = q.rsample()
        reconstruction = -self.observation(z).log_prob(x.flatten(1)).sum(-1).mean()
        kl = (q.log_prob(z).sum(-1) - self.prior_log_prob(z)).mean()
        return reconstruction + kl, reconstruction, kl


class LatentFMVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_features, flow_hidden_features, activation='softplus'):
        super().__init__()
        self.vae = GaussianVAE(input_dim, latent_dim, hidden_features, activation)
        self.flow = FlowMatching(latent_dim, flow_hidden_features, activation)
