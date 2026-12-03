"""SCFM estimators; all retain the repository's mean-over-vector normalization."""
import torch


ESTIMATORS = ('single', 'mean4', 'cross')


def draw_count(estimator):
    if estimator not in ESTIMATORS:
        raise ValueError(f'Unknown SCFM estimator: {estimator}')
    return {'single': 1, 'mean4': 4, 'cross': 2}[estimator]


def matching_loss(velocities, target, estimator):
    if len(velocities) != draw_count(estimator):
        raise ValueError('Wrong number of independent posterior draws')
    if estimator == 'cross':
        return ((velocities[0] - target) * (velocities[1] - target)).mean()
    velocity = velocities[0] if estimator == 'single' else torch.stack(velocities).mean(0)
    return (velocity - target).square().mean()


def gradient_variability(module, x, seed=123, repeats=8):
    """Repeated posterior draws for one fixed x, source noise and interpolation grid.

    This is within-minibatch estimator variability, not across-minibatch variance.
    No optimizer updates are performed, and training .grad buffers are untouched.
    """
    from evaluation_baselines import evaluation_seed
    if repeats < 2:
        raise ValueError('Gradient sample variance needs at least two repeats')
    parameters = [p for p in module.parameters() if p.requires_grad]
    mean, m2, norms, losses = None, None, [], []
    with evaluation_seed(seed):
        times = torch.linspace(.1, .9, len(x), device=x.device, dtype=x.dtype)
        if hasattr(module.flow_matching_loss, 'fixz') and not module.flow_matching_loss.fixz:
            times = times[:1]
        source = torch.randn_like(x)
        for _ in range(repeats):
            loss = module.flow_matching_loss(x, times=times, source=source)
            grads = torch.autograd.grad(loss, parameters, allow_unused=True)
            flat = torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1)
                              for p, g in zip(parameters, grads)])
            if not torch.isfinite(flat).all():
                raise ValueError('Non-finite gradients in variability diagnostic')
            losses.append(loss.item())
            norms.append(flat.norm().item())
            if mean is None:
                mean, m2 = flat.clone(), torch.zeros_like(flat)
            else:
                delta = flat - mean
                mean += delta / len(losses)
                m2 += delta * (flat - mean)
    variance = m2 / (repeats - 1)
    return dict(gradient_variance=variance.mean().item(), gradient_variance_trace=variance.sum().item(),
                gradient_norm_mean=sum(norms) / repeats,
                gradient_repeats=repeats, gradient_batch_size=len(x),
                gradient_variability_protocol='fixed observations, source and time; resampled posterior; sample variance',
                gradient_probe_losses=losses)
