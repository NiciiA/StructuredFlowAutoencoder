"""Fixed-prior mixture and linear Gaussian dynamics VAEs (SFA Appendix B).

These are readable amortized ELBO baselines, not natural-gradient SVAE solvers.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from models.nn import MLP
from models.unet import timestep_embedding


def gaussian_kl(mean, scale, prior_mean, prior_scale):
    """KL of diagonal Gaussians, summed over the last (latent) dimension."""
    return (torch.log(prior_scale / scale)
            + (scale.square() + (mean - prior_mean).square()) / (2 * prior_scale.square()) - .5).sum(-1)


def gaussian_nll(value, mean, scale):
    return .5 * ((value - mean) / scale).square() + scale.log() + .5 * math.log(2 * math.pi)


class MixtureSVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, components, hidden_features,
                 encoder_hidden_features=(), assignment_hidden_features=(), activation='softplus',
                 alpha=1., prior_radius=2., prior_scale=.1, temperature=1., min_scale=1e-3):
        super().__init__()
        self.latent_dim, self.components = latent_dim, components
        self.temperature, self.min_scale = temperature, min_scale
        fct = nn.Tanh() if activation == 'tanh' else nn.Softplus()
        self.assignment = MLP(input_dim, components, list(assignment_hidden_features), fct=fct)
        self.encoder = MLP(input_dim + components, 2 * latent_dim, list(encoder_hidden_features), fct=fct)
        self.decoder = MLP(latent_dim, 2 * input_dim, hidden_features, fct=fct)
        concentration = torch.as_tensor(alpha, dtype=next(self.parameters()).dtype).expand(components).clone()
        if bool((concentration <= 0).any()):
            raise ValueError('Dirichlet concentrations must be positive')
        # The paper fixes SVAE priors. Condition pi at its Dirichlet mean; no q(pi)
        # is optimized and there is no variational Dirichlet KL/update.
        self.register_buffer('alpha', concentration)
        means = torch.zeros(components, latent_dim)
        if latent_dim >= components:
            means[:, :components] = prior_radius * torch.eye(components)
        else:
            means[:, 0] = torch.linspace(-prior_radius, prior_radius, components)
        self.register_buffer('prior_mean', means)
        self.register_buffer('prior_scale', torch.full_like(means, prior_scale))

    def posterior(self, x):
        flat = x.flatten(1)
        logits = self.assignment(flat)
        one_hot = torch.eye(self.components, device=flat.device, dtype=flat.dtype)
        context = torch.cat((flat[:, None].expand(-1, self.components, -1),
                             one_hot[None].expand(len(flat), -1, -1)), dim=-1)
        mean, raw_scale = self.encoder(context).chunk(2, dim=-1)
        return logits, mean, F.softplus(raw_scale) + self.min_scale

    def sample_posterior(self, x):
        logits, mean, scale = self.posterior(x)
        choice = self.draw_class(logits)
        selected_mean = (choice[..., None] * mean).sum(1)
        selected_scale = (choice[..., None] * scale).sum(1)
        return selected_mean + selected_scale * torch.randn_like(selected_mean)

    def draw_class(self, logits):
        # Older MPS exponential_ can return exactly zero. log(0) then makes
        # the Gumbel softmax and its gradients NaN. Keep the same draw/law,
        # replacing only that unrepresentable endpoint before taking log.
        exponential = torch.empty_like(logits).exponential_().clamp_min(torch.finfo(logits.dtype).tiny)
        probabilities = ((logits - exponential.log()) / self.temperature).softmax(-1)
        hard = F.one_hot(probabilities.argmax(-1), self.components).to(logits.dtype)
        return hard - probabilities.detach() + probabilities

    def encode(self, x):
        logits, mean, _ = self.posterior(x)
        return (logits.softmax(-1)[..., None] * mean).sum(1)

    def observation(self, z):
        mean, raw_scale = self.decoder(z).chunk(2, dim=-1)
        return mean, F.softplus(raw_scale) + self.min_scale

    def loss(self, x):
        logits, means, scales = self.posterior(x)
        probabilities = logits.softmax(-1)
        # A hard Gumbel draw has categorical q(c|x) in the forward pass;
        # straight-through gradients are the paper-style categorical relaxation.
        choice = self.draw_class(logits)
        mean = (choice[..., None] * means).sum(1)
        scale = (choice[..., None] * scales).sum(1)
        z = mean + scale * torch.randn_like(mean)
        observed_mean, observed_scale = self.observation(z)
        reconstruction = gaussian_nll(x.flatten(1), observed_mean, observed_scale).sum(-1).mean()
        continuous_kl = (probabilities * gaussian_kl(means, scales, self.prior_mean, self.prior_scale)).sum(-1).mean()
        prior_probabilities = self.alpha / self.alpha.sum()
        categorical_kl = (probabilities * (logits.log_softmax(-1) - prior_probabilities.log())).sum(-1).mean()
        return reconstruction + continuous_kl + categorical_kl, {
            'reconstruction_loss': reconstruction, 'gaussian_kl': continuous_kl, 'categorical_kl': categorical_kl}

    def generate(self, n, observation_noise=True):
        classes = torch.multinomial(self.alpha / self.alpha.sum(), n, replacement=True)
        z = self.prior_mean[classes] + self.prior_scale[classes] * torch.randn(
            n, self.latent_dim, device=self.prior_mean.device, dtype=self.prior_mean.dtype)
        mean, scale = self.observation(z)
        return mean + scale * torch.randn_like(mean) if observation_noise else mean


class GLDSVAE(nn.Module):
    def __init__(self, frame_dim, latent_dim, hidden_features, context_dim=64, position_dim=8, min_scale=1e-3):
        super().__init__()
        from src_sfa.sfa_lds import LatentDynamicalSystem
        self.latent_dim, self.position_dim, self.min_scale = latent_dim, position_dim, min_scale
        # Exactly the existing fixed linear-Gaussian prior, including its constants.
        self.prior = LatentDynamicalSystem(latent_dim)
        self.frame_encoder = nn.Sequential(nn.LayerNorm(frame_dim), nn.Linear(frame_dim, context_dim), nn.Tanh())
        self.history = nn.GRUCell(latent_dim, context_dim)
        self.query = nn.Linear(context_dim, context_dim)
        self.key = nn.Linear(context_dim, context_dim)
        self.value = nn.Linear(context_dim, context_dim)
        self.posterior_network = MLP(2 * context_dim + position_dim, 2 * latent_dim, [context_dim], fct=nn.Tanh())
        self.decoder = MLP(latent_dim, 2 * frame_dim, hidden_features, fct=nn.Tanh())
        self.context_dim = context_dim

    def posterior(self, x, sample=True, indices=None):
        batch, steps = x.shape[:2]
        frames = x.flatten(2)
        if indices is None:
            indices = torch.arange(steps, device=x.device, dtype=x.dtype)[None].expand(batch, -1) / steps
        indices = indices.to(device=x.device, dtype=x.dtype)
        # Physical sequence positions only. There is no flow interpolation time.
        positions = timestep_embedding(indices.reshape(-1), self.position_dim).reshape(batch, steps, -1).to(x.dtype)
        embeddings = self.frame_encoder(frames)
        keys, values = self.key(embeddings), self.value(embeddings)
        hidden = x.new_zeros(batch, self.context_dim)
        previous = None
        draws, means, scales, kls = [], [], [], []
        for s in range(steps):
            if previous is not None:
                hidden = self.history(previous, hidden)
            weights = (self.query(hidden)[:, None] * keys).sum(-1) / math.sqrt(self.context_dim)
            attended = (weights.softmax(-1)[..., None] * values).sum(1)
            context = torch.cat((hidden, attended, positions[:, s].clone()), -1)
            mean, raw_scale = self.posterior_network(context).chunk(2, -1)
            scale = F.softplus(raw_scale) + self.min_scale
            if previous is None:
                prior_mean = self.prior.mu1.expand_as(mean)
                prior_scale = torch.exp(.5 * self.prior.log_Q1)
            else:
                prior_mean = previous @ self.prior.A.T
                prior_scale = torch.exp(.5 * self.prior.log_Q)
            kls.append(gaussian_kl(mean, scale, prior_mean, prior_scale))
            previous = mean + scale * torch.randn_like(mean) if sample else mean
            draws.append(previous)
            means.append(mean)
            scales.append(scale)
        return torch.stack(draws, 1), torch.stack(means, 1), torch.stack(scales, 1), torch.stack(kls, 1)

    def observation(self, z):
        mean, raw_scale = self.decoder(z).chunk(2, -1)
        return mean, F.softplus(raw_scale) + self.min_scale

    def loss(self, x, indices=None):
        z, _, _, conditional_kls = self.posterior(x, indices=indices)
        mean, scale = self.observation(z)
        reconstruction = gaussian_nll(x.flatten(2), mean, scale).flatten(1).sum(-1).mean()
        # Each analytic conditional KL is evaluated along the same reparameterized
        # q-history. This is a Monte Carlo estimate of the full sequential KL.
        kl = conditional_kls.sum(-1).mean()
        return reconstruction + kl, {'reconstruction_loss': reconstruction, 'sequential_kl': kl}

    def generate(self, n, steps, observation_noise=True):
        previous = self.prior.mu1 + torch.exp(.5 * self.prior.log_Q1) * torch.randn(
            n, self.latent_dim, device=self.prior.mu1.device, dtype=self.prior.mu1.dtype)
        states = [previous]
        for _ in range(1, steps):
            previous = previous @ self.prior.A.T + torch.exp(.5 * self.prior.log_Q) * torch.randn_like(previous)
            states.append(previous)
        mean, scale = self.observation(torch.stack(states, 1))
        return mean + scale * torch.randn_like(mean) if observation_noise else mean
