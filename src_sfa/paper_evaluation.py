"""Versioned paper-oriented measurements; old evaluation files are never replaced."""
import json
import hashlib
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.distributions import Normal
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from torchmetrics.functional.image import structural_similarity_index_measure

from evaluation_baselines import evaluation_seed, evaluation_data, observation_space, finite_metrics

PROTOCOL = 'paper-v1'


def soft_nmi_eq16(probabilities, labels):
    """Literal I(Y;C)/(H(Y)+H(C)) in Eq.16. Its maximum is 1/2, not 1.

    The paper's stated range and Table 3 values disagree with this formula.
    Keep the legacy repository score and the conventional factor-two NMI separate.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    _, labels = np.unique(labels, return_inverse=True)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError('softNMI requires finite normalized class probabilities')
    joint = np.eye(labels.max() + 1)[labels].T @ p / len(p)
    def entropy(values):
        values = values[values > 0]
        return -float((values * np.log(values)).sum())
    denominator = entropy(joint.sum(0)) + entropy(joint.sum(1))
    if denominator == 0:
        return None
    return max(0., denominator - entropy(joint)) / denominator


def exact_w1_batches(real, fake, batch_size):
    """Exact equal-weight EMD within each batch; reproduce the released rescaling."""
    raw, normalized, sizes, scales = [], [], [], []
    if len(real) != len(fake):
        raise ValueError('The released equal-weight assignment protocol needs equal sample counts')
    for start in range(0, len(real), batch_size):
        cost = cdist(real[start:start + batch_size], fake[start:start + batch_size])
        rows, columns = linear_sum_assignment(cost)
        distance = float(cost[rows, columns].mean())
        scale = float(cost.max()) * .1
        raw.append(distance)
        normalized.append(distance / scale if scale > 0 else (0. if distance == 0 else None))
        sizes.append(len(cost))
        scales.append(scale)
    return dict(raw=float(np.average(raw, weights=sizes)),
                author_scaled=float(np.average(normalized, weights=sizes)),
                batch_sizes=sizes, cost_scales=scales)


def posterior_draw(module, x):
    """A paired z draw and log q(z|x); no proxy density for deterministic encoders."""
    native = hasattr(module, 'module')
    flat = x.flatten(1)
    if native:
        m = module.module
        if module.mixture:
            logits, choice = m.Rt.rsample(flat, x.new_tensor(0.))
            joint = getattr(module.config.flow, 'posterior_conditioning', 'logits') == 'categorical'
            context = choice if joint else logits
            z = m.rt.rsample(context, flat)
            if joint:
                eye = torch.eye(logits.shape[-1], device=x.device, dtype=x.dtype)
                components = [m.rt.log_prob(eye[k].expand(len(x), -1), flat, z)
                              for k in range(len(eye))]
                qlog = torch.logsumexp(logits.log_softmax(-1) + torch.stack(components, -1), -1)
            else:
                qlog = m.rt.log_prob(logits, flat, z)
            return z, qlog
        if getattr(module.config.flow, 'posterior_deterministic', False):
            return m.rt(flat).mean, None
        if module.config.flow.fix_z:
            q = m.rt(flat)
            z = q.rsample()
            return z, q.log_prob(z).sum(-1)
        z = module.encode(x)
        return z, m.rt.log_prob(z, flat, 0., m.priorz)
    kind, model = module.kind, module.model
    if kind in ('vampvae', 'latentfm_vae'):
        vae = model.vae if kind == 'latentfm_vae' else model
        q = vae.posterior(x)
        z = q.rsample()
        return z, q.log_prob(z).sum(-1)
    if kind == 'vae':
        mean, log_var = model.encode(x)
        q = Normal(mean, (.5 * log_var).exp())
        z = q.rsample()
        return z, q.log_prob(z).sum(-1)
    if kind == 'mixture_svae':
        logits, means, scales = model.posterior(x)
        choice = model.draw_class(logits)
        z = (choice[..., None] * means).sum(1) + (choice[..., None] * scales).sum(1) * torch.randn_like(means[:, 0])
        qlog = torch.logsumexp(logits.log_softmax(-1) + Normal(means, scales).log_prob(z[:, None]).sum(-1), -1)
        return z, qlog
    return module.encode(x), None


def conditional_log_prob(module, x, z):
    if z is None:
        return None
    if hasattr(module, 'module'):
        return module.module.vt.log_prob(x, z, t=0.)
    model = module.model
    if module.kind == 'vae':
        return Normal(model.decoder(z), torch.ones_like(x.flatten(1))).log_prob(x.flatten(1)).sum(-1)
    if module.kind in ('vampvae', 'latentfm_vae'):
        vae = model.vae if module.kind == 'latentfm_vae' else model
        return vae.observation(z).log_prob(x.flatten(1)).sum(-1)
    if module.kind == 'mixture_svae':
        mean, scale = model.observation(z)
        return Normal(mean, scale).log_prob(x.flatten(1)).sum(-1)
    return None


def prediction(module, x, z):
    if z is None:
        return None
    return module.decode_latent(z, torch.randn_like(x))


def training_pinwheel(config, n, seed):
    """Aggregate q(z) from training draws, independently of the held-out reference."""
    import tempfile
    from dataloader.dataloader_pinwheel import PINWHEEL
    with evaluation_seed(seed), tempfile.TemporaryDirectory() as directory:
        dataset = PINWHEEL(config.data.samplesize, directory, gen=True, num_classes=config.data.n_classes)
        ids = np.random.choice(len(dataset), n, replace=n > len(dataset))
        return torch.from_numpy(dataset.X[ids].astype('float32'))


def emnist_ood(config, n, seed):
    from torchvision.datasets import EMNIST
    from dataloader.dataloader_mnist import transform
    from urllib.error import URLError
    # The released runner uses 'balanced' (0123456789ABCDEFGHIJ...), but train=True.
    # Use the official test split to obey the paper's held-out protocol.
    try:
        dataset = EMNIST('data', split='balanced', train=False, download=True, transform=transform)
    except (RuntimeError, URLError):
        # NIST's old URL currently redirects to HTML. The dataset authors host
        # the same archive; torchvision still verifies its original MD5.
        original_url = EMNIST.url
        try:
            EMNIST.url = 'https://rds.westernsydney.edu.au/Institutes/MARCS/BENS/EMNIST/emnist-gzip.zip'
            dataset = EMNIST('data', split='balanced', train=False, download=True, transform=transform)
        finally:
            EMNIST.url = original_url
    if list(dataset.classes[:20]) != list('0123456789ABCDEFGHIJ'):
        raise ValueError('Unexpected EMNIST label mapping')
    rng = np.random.default_rng(seed)
    targets = np.asarray(dataset.targets)
    counts = [n // 20 + (label < n % 20) for label in range(20)]
    ids = np.concatenate([rng.choice(np.flatnonzero(targets == label), count, replace=False)
                          for label, count in enumerate(counts)])
    return torch.stack([dataset[int(i)][0] for i in ids]), torch.from_numpy(targets[ids]).long()


def clustering(z, labels, clusters):
    assignments = KMeans(n_clusters=clusters, random_state=42, n_init='auto').fit_predict(z)
    return dict(nmi=float(normalized_mutual_info_score(labels, assignments)),
                ari=float(adjusted_rand_score(labels, assignments)))


def latent_plot(z, y, path, dimensions=2):
    if z is None or len(z) < 4:
        return
    z = z.reshape(len(z), -1)
    if z.shape[1] < dimensions:
        z = np.pad(z, ((0, 0), (0, dimensions - z.shape[1])))
    perplexity = min(50 if dimensions == 2 else 30, len(z) - 1)
    xy = TSNE(n_components=dimensions, perplexity=perplexity, random_state=42, init='pca').fit_transform(z)
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection='3d' if dimensions == 3 else None)
    if dimensions == 3:
        ax.scatter(xy[:, 0], xy[:, 1], xy[:, 2], c=y, cmap='tab20', s=8)
    else:
        ax.scatter(xy[:, 0], xy[:, 1], c=y, cmap='tab20', s=8)
    ax.set_title('Posterior samples; t-SNE')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def digit_figures(real, predicted, probabilities, labels, destination):
    if predicted is None:
        return
    ids = [int(np.flatnonzero(labels == label)[0]) for label in range(10) if np.any(labels == label)]
    rows = 3 if probabilities is not None else 2
    fig, axes = plt.subplots(rows, len(ids), figsize=(max(4, len(ids)), 1.5 * rows), squeeze=False)
    for col, i in enumerate(ids):
        for row, values in enumerate([real, predicted]):
            axes[row, col].imshow(values[i, 0], cmap='gray', vmin=0, vmax=1); axes[row, col].axis('off')
        if probabilities is not None:
            axes[2, col].bar(np.arange(probabilities.shape[1]), probabilities[i]); axes[2, col].set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(destination / 'posterior_predictive_classes.png'); plt.close(fig)


def evaluate_paper(module, x, y, destination, seed=123, smoke=False, indices=None, repeats=8):
    """Model-specific measurements with explicit units and protocol metadata."""
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    config = module.config
    dataset = config.data.dataset
    metadata = dict(protocol=PROTOCOL, seed=seed, smoke=smoke, n_eval=len(x),
                    observations_sha256=hashlib.sha256(x.cpu().contiguous().numpy().tobytes() +
                                                      y.cpu().contiguous().numpy().tobytes()).hexdigest(),
                    split=getattr(config.evaluation, 'split', 'test'),
                    probability_units='sum over feature/latent coordinates, mean over observations; transformed model-input space; q approximation, not exact Bayesian p(z|x)',
                    kmeans=dict(random_state=42, n_init='auto'),
                    likelihood_method='native CNF: one fixed Rademacher Hutchinson probe per solve; original solver/tolerances; Gaussian: analytic')
    metrics = {}
    device_x = x.to(device=module.device, dtype=module.dtype)
    labels = y.cpu().numpy()
    real = observation_space(x, config).float().numpy()
    if dataset == 'PENDULUM':
        predictions, states = [], []
        with evaluation_seed(seed), torch.no_grad():
            for start in range(0, len(x), 8):
                part = device_x[start:start + 8]
                if indices is not None:
                    if hasattr(module, 'module'):
                        module.indices = indices[start:start + 8]
                    else:
                        module.evaluation_indices = indices[start:start + 8].to(module.device)
                pred = module.posterior_predictive(part)
                if pred is None and getattr(module, 'kind', None) == 'latentfm':
                    # The deterministic AE has a point reconstruction, not a density.
                    pred = prediction(module, part, module.encode(part))
                if pred is not None:
                    if not torch.isfinite(pred).all():
                        raise ValueError('Non-finite Pendulum prediction before inverse transform')
                    predictions.append(pred.detach().cpu())
                state = module.latent_trajectory(part, sample=True) if hasattr(module, 'latent_trajectory') else None
                if state is not None:
                    states.append(state.detach().cpu())
        predicted = observation_space(torch.cat(predictions), config).float() if predictions else None
        metrics.update(rmse_x_released_reduction=None, rmse_x_pixel=None, rmse_z_paper_angle_velocity=None)
        metadata.update(evaluation_unit='overlapping fixed-length trajectory windows, not 300 independent episodes',
                        source_trajectories=config.data.test_count, source_length=config.data.Stotal,
                        horizon=config.data.S, source_state_coordinates='Cartesian endpoint x/y; no rotation, alignment or rescaling',
                        paper_latent_rmse_status='N/A: paper says angle/angular velocity; released cache targets are Cartesian endpoints',
                        paper_observation_rmse_status='released row reduction on [0,1] observations; published scale/unit is not fully specified',
                        observation_estimator='deterministic AE reconstruction' if getattr(module, 'kind', None) == 'latentfm' else
                                              'posterior predictive sample' if predicted is not None else 'unavailable: unconditional FM has no reconstruction')
        if predicted is not None:
            if not torch.isfinite(predicted).all():
                raise ValueError('Non-finite Pendulum posterior prediction')
            error = predicted - torch.from_numpy(real)
            metrics['rmse_x_released_reduction'] = error.square().sum(-1).mean(1).sqrt().mean().item()
            metrics['rmse_x_pixel'] = error.square().mean().sqrt().item()
            display = predicted.numpy()
        else:
            with evaluation_seed(seed + 2), torch.no_grad():
                generated = module.generate(min(4, len(x))).cpu()
                if not torch.isfinite(generated).all():
                    raise ValueError('Non-finite generated Pendulum trajectory before inverse transform')
                display = observation_space(generated, config).float().numpy()
            if not np.isfinite(display).all():
                raise ValueError('Non-finite generated Pendulum trajectory')
        state_values = torch.cat(states) if states else None
        if state_values is not None:
            if not torch.isfinite(state_values).all():
                raise ValueError('Non-finite Pendulum posterior trajectory')
            metrics['rmse_z_cartesian_raw'] = (state_values - y).square().sum(-1).mean(1).sqrt().mean().item()
        np.savez_compressed(destination / 'trajectories.npz', real=real,
                            predicted=predicted.numpy() if predicted is not None else np.empty(0),
                            generated=display if predicted is None else np.empty(0),
                            states=state_values.numpy() if state_values is not None else np.empty(0), targets=labels)
        fig, axes = plt.subplots(3 if states else 2, 1, figsize=(12, 5))
        frame_ids = np.linspace(0, config.data.S - 1, min(config.data.S, 12), dtype=int)
        axes[0].imshow(np.concatenate([real[0, i, 0] for i in frame_ids], axis=1), cmap='gray', vmin=0, vmax=1)
        axes[0].set_title('Held-out reference')
        axes[1].imshow(np.concatenate([display[0, i, 0] for i in frame_ids], axis=1), cmap='gray', vmin=0, vmax=1)
        axes[1].set_title(metadata['observation_estimator'] if predicted is not None else 'Unconditional generation (unpaired)')
        if states:
            axes[2].plot(labels[0], label=['target x', 'target y'])
            axes[2].plot(state_values[0].numpy(), linestyle='--', label=['inferred z0', 'inferred z1'])
            axes[2].legend(ncol=4, fontsize=7)
            axes[2].set_xlabel('Aligned frame within window; no latent alignment')
        fig.tight_layout()
        fig.savefig(destination / 'trajectory_comparison.png')
        plt.close(fig)
    else:
        latents, qlogs, likelihoods, predictions, probabilities = [], [], [], [], []
        with evaluation_seed(seed), torch.inference_mode(False), torch.no_grad():
            for start in range(0, len(x), 32):
                part = device_x[start:start + 32].clone()
                z, qlog = posterior_draw(module, part)
                likelihood = conditional_log_prob(module, part, z)
                pred = prediction(module, part, z)
                probs = module.class_probabilities(part) if hasattr(module, 'class_probabilities') else None
                for values, value in [(latents,z),(qlogs,qlog),(likelihoods,likelihood),(predictions,pred),(probabilities,probs)]:
                    if value is not None:
                        if not torch.isfinite(value).all(): raise ValueError('Non-finite paper evaluation output')
                        values.append(value.detach().cpu())
        z = torch.cat(latents).numpy() if latents else None
        predicted = observation_space(torch.cat(predictions), config).float().numpy() if predictions else None
        probs = torch.cat(probabilities).numpy() if probabilities else None
        metrics['log_p_x_given_z'] = torch.cat(likelihoods).mean().item() if likelihoods else None
        metrics['log_q_z_given_x'] = torch.cat(qlogs).mean().item() if qlogs else None
        if z is not None:
            scores = clustering(z, labels, config.data.n_classes)
            metrics.update(latent_nmi=scores['nmi'], latent_ari=scores['ari'])
        if dataset == 'PinWheel':
            pool = training_pinwheel(config, len(x), getattr(config, 'seed', seed)).to(device=module.device,dtype=module.dtype)
            caption, prior, generated_z = [], [], []
            with evaluation_seed(seed + 2), torch.no_grad():
                for start in range(0, len(x), 500):
                    part = pool[start:start + 500]
                    if getattr(module, 'kind', None) in ('fm', 'latentfm', 'latentfm_vae'):
                        fake = module.generate(len(part))
                    else:
                        code, _ = posterior_draw(module, part)
                        fake = module.decode_latent(code, torch.randn_like(part))
                    old = module.generate(len(part))
                    if not torch.isfinite(fake).all() or not torch.isfinite(old).all():
                        raise ValueError('Non-finite generated Pinwheel observations')
                    caption.append(fake.detach().cpu())
                    prior.append(old.detach().cpu())
                    code, _ = posterior_draw(module, fake)
                    if code is not None:
                        if not torch.isfinite(code).all():
                            raise ValueError('Non-finite inferred latent of generated Pinwheel observations')
                        generated_z.append(code.detach().cpu())
            fake = torch.cat(caption).float().numpy()
            source = torch.cat(prior).float().numpy()
            caption_w1 = exact_w1_batches(real, fake, 500)
            released_w1 = exact_w1_batches(real, source, 500)
            metrics.update(w1_caption_author_scaled=caption_w1['author_scaled'], w1_caption_raw_batchmean=caption_w1['raw'],
                           w1_fixed_prior_author_scaled=released_w1['author_scaled'])
            metadata.update(pinwheel_sampling='caption: training aggregate q(z), then p(x|z); FM/LatentFM use their fitted generator; fixed-prior generation reported separately',
                            w1='exact EMD per 500-sample batch, weighted batch mean; not sliced W1 or global 10000-point W1',
                            w1_normalization='released cost matrix divided by its own max * 0.1, separately per batch/model',
                            n_reference=len(real), n_generated=len(fake), transport_batch_sizes=caption_w1['batch_sizes'],
                            cost_scales=caption_w1['cost_scales'],
                            publication_status='reconstruction: caption aggregate differs from released fixed-prior sampling; full continuous code uses 10000/500, mixture code uses 2500/2500; paper does not fix counts/seeds')
            latent_fake = torch.cat(generated_z).numpy() if generated_z else None
            np.savez_compressed(destination / 'pinwheel_samples.npz', reference=real, reference_labels=labels, generated=fake,
                                generated_latent=latent_fake if latent_fake is not None else np.empty((0, 0)))
            fig, axes = plt.subplots(1,2,figsize=(10,4))
            count = min(500,len(x))
            axes[0].scatter(real[:count,0],real[:count,1],c=labels[:count],cmap='tab10',s=4)
            colors=latent_fake[:count,0] if latent_fake is not None else None
            axes[1].scatter(fake[:count,0],fake[:count,1],c=colors,cmap='hsv',s=4)
            for ax in axes: ax.set(xlim=(-20,20),ylim=(-20,20),aspect='equal')
            axes[0].set_title(f'Reference, n={count}');axes[1].set_title(f'Generated, n={count}; posterior colour')
            fig.tight_layout();fig.savefig(destination/'pinwheel_comparison.png');plt.close(fig)
            metrics['generated_outside_plot_axes_fraction']=float((np.abs(fake)>20).any(1).mean())
        elif dataset == 'MNIST':
            if predicted is not None:
                metrics['posterior_predictive_ssim'] = structural_similarity_index_measure(torch.from_numpy(predicted),torch.from_numpy(real),data_range=1.).item()
            with evaluation_seed(seed + 2),torch.no_grad():
                generated = torch.cat([module.generate(min(32,len(x)-s)).detach().cpu() for s in range(0,len(x),32)])
            if not torch.isfinite(generated).all():
                raise ValueError('Non-finite generated MNIST observations before inverse transform')
            from vendi_score import vendi
            pixels = observation_space(generated,config).float().flatten(1).numpy()
            metrics['vendi_generated_observations']=float(vendi.score_dual(pixels,normalize=True))
            metrics['vendi_posterior_latents']=float(vendi.score_dual(z,normalize=True)) if z is not None else None
            metadata['vendi_status']='released MNIST code scores posterior latents; generated-observation Vendi is a separate metric'
            if probs is not None:
                hard=probs.argmax(-1)
                metrics.update(class_nmi=float(normalized_mutual_info_score(labels,hard)),class_ari=float(adjusted_rand_score(labels,hard)),
                               soft_nmi_eq16=soft_nmi_eq16(probs,labels))
                metrics['soft_nmi_symmetric']=2*metrics['soft_nmi_eq16'] if metrics['soft_nmi_eq16'] is not None else None
                metadata['soft_nmi_status']='Eq16 literal range [0,0.5]; published scores >0.5 cannot use this normalization. Symmetric factor-two score is separately named.'
            metrics.update(ood_nmi=None,ood_ari=None)
            if z is not None and not smoke:
                from urllib.error import URLError
                try:
                    ox,oy=emnist_ood(config,1000,seed)
                except (RuntimeError, URLError) as error:
                    metadata.update(ood_status='blocked', ood_error=str(error),
                                    ood_action='Supply official EMNIST balanced IDX files in data/EMNIST/raw; no substitute data is used')
                else:
                    with evaluation_seed(seed+3),torch.no_grad():
                        oz=torch.cat([posterior_draw(module,part.to(device=module.device,dtype=module.dtype))[0].detach().cpu()
                                      for part in ox.split(32)]).numpy()
                    scores=clustering(oz,oy.numpy(),20)
                    metrics.update(ood_nmi=scores['nmi'],ood_ari=scores['ari'])
                    metadata['ood_status']='completed'
                    latent_plot(oz,oy.numpy(),destination/'emnist_latent.png')
            metadata['ood_protocol']='EMNIST balanced official test, labels 0..19 = digits 0..9 and letters A..J; 1000 stratified samples, KMeans k=20; not run in smoke. Released loader uses train=True and 6000, a documented difference.'
            digit_figures(real,predicted,probs,labels,destination)
            latent_plot(z,labels,destination/'latent_tsne.png')
            if probs is not None: latent_plot(z,labels,destination/'latent_tsne_3d.png',3)
            np.savez_compressed(destination/'mnist_samples.npz',reference=real,predicted=predicted if predicted is not None else np.empty(0),
                                generated=observation_space(generated,config).numpy(),latent=z if z is not None else np.empty(0),
                                probabilities=probs if probs is not None else np.empty(0),labels=labels)
    probes=None
    if hasattr(module,'module') and hasattr(module.module,'flow_matching_loss'):
        from scfm import compare_estimators
        if dataset=='PENDULUM':
            # Match the training batch for recurrent GPU backward (very small
            # batches trigger an MPS GRU backward failure in PyTorch 2.2).
            batch_size = min(config.training.batch_size, len(x))
            probe=device_x[:batch_size].transpose(0,1).contiguous()
            grid=indices[:len(probe[0])].T.contiguous().to(device=module.device,dtype=module.dtype) if indices is not None else None
            if grid is not None and module.device.type=='mps':grid=[row.clone() for row in grid]
        else:
            probe=device_x[:min(8,len(x))];grid=None
        with torch.enable_grad():
            probes=compare_estimators(module.module,probe,seed,repeats,grid)
        (destination/'estimator_comparison.json').write_text(json.dumps(probes,indent=2,allow_nan=False)+'\n')
    return dict(protocol=metadata,metrics=finite_metrics(metrics),estimator_comparison=probes,
                figures=[str(p.resolve()) for p in destination.glob('*.png')])
