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


def compare_estimators(module, x, seed=123, repeats=8, indices=None):
    """Compare MC estimators at ONE parameter state, with fixed observations/noise/time.

    Only the SCFM term is probed: adaptive regularizer weights are not unbiased MC
    estimators of the squared conditional mean. Training losses are unchanged.
    """
    import hashlib
    from evaluation_baselines import evaluation_seed
    if repeats < 2:
        raise ValueError('At least two repeats are required for sample variances')
    loss_fn = module.flow_matching_loss
    parameters = [p for p in module.parameters() if p.requires_grad]
    fingerprint = hashlib.sha256(b''.join(p.detach().cpu().contiguous().numpy().tobytes()
                                         for p in parameters)).hexdigest()
    sequential = hasattr(loss_fn, 'sample_history')
    original, alpha = loss_fn.estimator, loss_fn.alpha
    recurrent_modes = [(m, m.training) for m in module.modules()
                       if isinstance(m, (torch.nn.GRU, torch.nn.LSTM, torch.nn.RNN))]
    rows = {}
    try:
        # Recurrent GPU backward needs training-mode reserves. These released
        # GRUs have zero dropout; all other modules retain their evaluation mode.
        for recurrent, _ in recurrent_modes:
            recurrent.train()
        loss_fn.alpha = 0.
        with evaluation_seed(seed):
            source = torch.randn_like(x)
            times = (x.new_tensor([.5]) if sequential or not getattr(loss_fn, 'fixz', True)
                     else torch.linspace(.1, .9, len(x), device=x.device, dtype=x.dtype))
        for estimator in ESTIMATORS:
            loss_fn.estimator = estimator
            losses, mean, m2 = [], None, None
            with evaluation_seed(seed + 1):
                for _ in range(repeats):
                    kwargs = dict(times=times, source=source)
                    if sequential:
                        kwargs['indices'] = indices
                    loss = loss_fn(x, **kwargs)
                    gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
                    flat = torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten()
                                      for p, g in zip(parameters, gradients)])
                    if not torch.isfinite(loss) or not torch.isfinite(flat).all():
                        raise ValueError('Non-finite estimator probe loss or gradient')
                    losses.append(loss.item())
                    if mean is None:
                        mean, m2 = flat.clone(), torch.zeros_like(flat)
                    else:
                        delta = flat - mean
                        mean += delta / len(losses)
                        m2 += delta * (flat - mean)
            values = x.new_tensor(losses)
            rows[estimator] = dict(loss_mean=values.mean().item(), loss_variance=values.var().item(),
                                   gradient_variance=(m2 / (repeats - 1)).mean().item(),
                                   gradient_variance_trace=(m2 / (repeats - 1)).sum().item())
    finally:
        loss_fn.estimator, loss_fn.alpha = original, alpha
        for recurrent, training in recurrent_modes:
            recurrent.train(training)
    return dict(parameter_fingerprint=fingerprint, repeats=repeats, seed=seed,
                batch_size=x.shape[1] if sequential else len(x),
                target='SCFM only, fixed source/time; no optimizer updates',
                posterior_history=('sampled' if loss_fn.sample_history else 'legacy means') if sequential else None,
                normalization='square/product after time sum, mean over observations/coordinates, divide S' if sequential else 'mean over minibatch and vector coordinates',
                categorical_gradient='straight-through relaxation, not an unbiased categorical gradient' if hasattr(loss_fn, 'Rt') else None,
                original_regularizer_alpha=alpha, estimators=rows)
