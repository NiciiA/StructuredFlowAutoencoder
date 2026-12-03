"""Small, shared figures and matched-noise latent-use checks."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

from evaluation_baselines import evaluation_seed, observation_space, save_samples


def latent_use_diagnostics(module, x, seed, return_samples=False):
    with evaluation_seed(seed + 2), torch.no_grad():
        value = x.to(device=module.device, dtype=module.dtype)
        z = module.sample_posterior(value) if hasattr(module, 'sample_posterior') else module.encode(value)
        if z is None:
            if return_samples:
                return None
            return dict(latent_use_effect_mse=None, conditioned_mse=None, shuffled_mse=None, shuffle_mse_gap=None)
        noise = torch.randn_like(value)
        permutation = torch.randperm(len(value), device=value.device)
        conditioned = module.decode_latent(z, noise.clone())
        shuffled = module.decode_latent(z[permutation], noise.clone())
        conditioned = observation_space(conditioned, module.config)
        shuffled = observation_space(shuffled, module.config)
        observed = observation_space(value, module.config)
        if return_samples:
            return observed.cpu(), conditioned.cpu(), shuffled.cpu()
        conditioned_mse = (conditioned - observed).square().mean().item()
        shuffled_mse = (shuffled - observed).square().mean().item()
        return dict(latent_use_effect_mse=(conditioned - shuffled).square().mean().item(),
                    conditioned_mse=conditioned_mse, shuffled_mse=shuffled_mse,
                    shuffle_mse_gap=shuffled_mse - conditioned_mse,
                    latent_use_protocol='same observations and base noise; posterior codes permuted across examples')


def save_diagnostics(module, x, y, directory, seed):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with evaluation_seed(seed), torch.no_grad():
        value = x.to(device=module.device, dtype=module.dtype)
        latent = module.encode(value)
        reconstruction = module.reconstruct(value)
        generated = module.generate(min(len(value), 64))
        probabilities = module.class_probabilities(value) if hasattr(module, 'class_probabilities') else None
    with evaluation_seed(seed + 1), torch.no_grad():
        predictive = module.posterior_predictive(value) if hasattr(module, 'posterior_predictive') else None
        states = module.latent_trajectory(value, sample=True) if hasattr(module, 'latent_trajectory') else None
    arrays = dict(observations=x.cpu().numpy(), labels_or_states=y.cpu().numpy(),
                  generated=generated.detach().cpu().numpy())
    for key, tensor in [('reconstruction', reconstruction), ('posterior_predictive', predictive),
                        ('latent', latent), ('class_probabilities', probabilities), ('latent_states', states)]:
        if tensor is not None:
            arrays[key] = tensor.detach().cpu().numpy()
    np.savez_compressed(directory / 'outputs.npz', **arrays)
    save_samples(generated, module.config, directory / 'unconditional.png', reference=x)
    data = module.config.data
    reference = observation_space(x.cpu(), module.config)
    if data.dataset == 'MNIST':
        reconstruction_label = 'Legacy predictive draw' if hasattr(module, 'module') else 'Mean-code reconstruction'
        panels = [('Original', reference), (reconstruction_label, reconstruction),
                  ('Posterior predictive draw', predictive), ('Unconditional generation', generated)]
        panels = [(label, observation_space(t.detach().cpu(), module.config) if label != 'Original' else t)
                  for label, t in panels if t is not None]
        count = min(8, *(len(t) for _, t in panels))
        fig, axes = plt.subplots(len(panels), count, figsize=(count * 1.2, len(panels) * 1.5), squeeze=False)
        for row, (label, images) in enumerate(panels):
            for i in range(count):
                axes[row, i].imshow(images[i, 0], cmap='gray', vmin=0, vmax=1)
                axes[row, i].set_xticks([])
                axes[row, i].set_yticks([])
            axes[row, 0].set_ylabel(label, fontsize=8)
        fig.tight_layout()
        fig.savefig(directory / 'comparison.png', dpi=140)
        plt.close(fig)
    elif data.dataset == 'PinWheel':
        samples = generated.detach().cpu()
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
        axes[0].scatter(*x.numpy().T, s=5, c=y.numpy(), cmap='tab10')
        with evaluation_seed(seed + 3), torch.no_grad():
            classes = module.class_probabilities(generated) if hasattr(module, 'class_probabilities') else None
            colors = classes.argmax(-1) if classes is not None else module.encode(generated)
        colors = None if colors is None else colors.detach().cpu().reshape(len(samples), -1)[:, 0].numpy()
        axes[1].scatter(*samples.numpy().T, s=5, c=colors, cmap='viridis')
        for ax, title in zip(axes, ['Held-out observations', 'Unconditional; color=inferred class/code']):
            ax.set_title(title, fontsize=9)
            ax.set_aspect('equal')
        fig.tight_layout()
        fig.savefig(directory / 'comparison.png', dpi=140)
        plt.close(fig)
    elif data.dataset == 'PENDULUM':
        chosen = predictive if predictive is not None else reconstruction
        if chosen is not None:
            observed = reference[0]
            predicted = observation_space(chosen.detach().cpu(), module.config)[0]
            times = np.linspace(0, len(observed) - 1, min(10, len(observed)), dtype=int)
            fig, axes = plt.subplots(2, len(times), figsize=(len(times), 3), squeeze=False)
            for j, t in enumerate(times):
                for i, sequence in enumerate([observed, predicted]):
                    axes[i, j].imshow(sequence[t, 0], cmap='gray', vmin=0, vmax=1)
                    axes[i, j].set_xticks([])
                    axes[i, j].set_yticks([])
                axes[0, j].set_title(f's={t}', fontsize=8)
            axes[0, 0].set_ylabel('Truth')
            axes[1, 0].set_ylabel('Predictive' if predictive is not None else 'Reconstruction')
            fig.tight_layout()
            fig.savefig(directory / 'comparison.png', dpi=140)
            plt.close(fig)
        if states is not None:
            state = states.detach().cpu()[0].numpy()
            truth = y[0].numpy()
            names = getattr(data, 'state_names', [f'cached state {i}' for i in range(truth.shape[-1])])
            fig, axes = plt.subplots(truth.shape[-1], 1, figsize=(8, 2.5 * truth.shape[-1]), squeeze=False)
            for i, ax in enumerate(axes[:, 0]):
                ax.plot(truth[:, i], label='Cached truth')
                ax.plot(state[:, i], label='Posterior draw (raw coordinates)')
                ax.set(xlabel='Physical frame index s', ylabel=names[i])
                ax.legend()
            fig.tight_layout()
            fig.savefig(directory / 'states_raw.png', dpi=140)
            plt.close(fig)
    if latent is not None and data.dataset != 'PENDULUM':
        z = latent.detach().cpu().numpy().reshape(len(x), -1)
        xy = PCA(2, svd_solver='full').fit_transform(z) if z.shape[1] > 1 else np.c_[z[:, 0], np.zeros(len(z))]
        fig, ax = plt.subplots(figsize=(6, 5))
        label_names = getattr(data, 'cell_types', None)
        for label in np.unique(y.numpy()):
            mask = y.numpy() == label
            name = label_names[int(label)] if label_names is not None else str(int(label))
            ax.scatter(*xy[mask].T, s=8, alpha=.7, label=name)
        ax.legend(title='Observed label', fontsize=7)
        ax.set(xlabel='Latent PC1', ylabel='Latent PC2')
        fig.tight_layout()
        fig.savefig(directory / 'latent.png', dpi=140)
        plt.close(fig)
    if probabilities is not None:
        fig, ax = plt.subplots(figsize=(8, 4))
        order = np.argsort(y.cpu().numpy())
        image = ax.imshow(probabilities.detach().cpu().numpy()[order].T, aspect='auto', vmin=0, vmax=1)
        ax.set(xlabel='Held-out examples sorted by observed label', ylabel='Inferred mixture class')
        fig.colorbar(image, ax=ax, label='q(c|x)')
        fig.tight_layout()
        fig.savefig(directory / 'assignments.png', dpi=140)
        plt.close(fig)
    matched = latent_use_diagnostics(module, x, seed, return_samples=True)
    if matched is not None:
        truth, conditioned, shuffled = matched
        np.savez_compressed(directory / 'latent_use.npz', observed=truth.numpy(),
                            conditioned=conditioned.numpy(), shuffled=shuffled.numpy())
        if data.dataset == 'MNIST':
            count = min(8, len(truth))
            fig, axes = plt.subplots(3, count, figsize=(count * 1.2, 4), squeeze=False)
            for row, (title, images) in enumerate(zip(['Truth', 'Conditioned', 'Shuffled'], matched)):
                for col in range(count):
                    axes[row, col].imshow(images[col, 0], cmap='gray', vmin=0, vmax=1)
                    axes[row, col].set_xticks([])
                    axes[row, col].set_yticks([])
                axes[row, 0].set_ylabel(title)
        else:
            # Show matched per-example errors for vectors or complete trajectories.
            fig, ax = plt.subplots(figsize=(7, 4))
            for title, images in [('Conditioned', conditioned), ('Shuffled', shuffled)]:
                errors = (images - truth).flatten(1).square().mean(1).numpy()
                ax.plot(errors, '.-', label=title)
            ax.set(xlabel='Held-out example', ylabel='Observation MSE', title='Matched initial noise')
            ax.legend()
        fig.tight_layout()
        fig.savefig(directory / 'latent_use.png', dpi=140)
        plt.close(fig)
