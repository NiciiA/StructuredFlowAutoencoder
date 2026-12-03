"""Small, explicitly synthetic files for IO/training tests; never production fallbacks."""
from pathlib import Path

import numpy as np


def make_rna(root, genes=12):
    import anndata as ad
    import pandas as pd
    from scipy.sparse import csr_matrix
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    values = np.log1p(np.random.default_rng(12).gamma(2, 1, size=(80, genes))).astype(np.float32)
    obs = pd.DataFrame(dict(cell_type=['T cell', 'B cell', 'NK cell', 'T cell'] * 20,
                            split_B=['train'] * 48 + ['valid'] * 16 + ['ood'] * 16),
                       index=[f'fixture-cell-{i}' for i in range(80)])
    data = ad.AnnData(csr_matrix(values), obs=obs,
                     var=pd.DataFrame(index=[f'gene-{i}' for i in range(genes)]))
    data.write_h5ad(root / 'kang_normalized_hvg.h5ad')
    return values


def make_pendulum(root, n=4, p=4, length=8, seed=11):
    from dataloader.Pendulum import Pendulum
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    params = Pendulum.pendulum_default_params()
    params[Pendulum.FRICTION_KEY] = .001
    params[Pendulum.LENGTH_KEY] = .12
    simulator = Pendulum(p, observation_mode=Pendulum.OBSERVATION_MODE_LINE,
                         transition_noise_std=0., observation_noise_std=1e-5,
                         seed=seed, pendulum_params=params, state_dim=2)
    observations, states, _, _ = simulator.sample_data_set(n, length, full_targets=False)
    np.savez_compressed(root / 'pendulum.npz', data=observations[:, :, None], states=states)


def extended_config(dataset, root, device='cpu'):
    root = Path(root)
    if dataset == 'RNA':
        data = dict(dataset='RNA', root=str(root / 'rna'), size=12, channel=1, n_classes=3,
                    label_key='cell_type', split_key='split_B', train_split='train',
                    val_split='valid', test_split='ood', num_workers=0, logit_transform=False)
    else:
        data = dict(dataset='PENDULUM', root=str(root / 'train'), val_root=str(root / 'val'),
                    test_root=str(root / 'test'), samplesize=4, test_samplesize=3, test_count=2,
                    p=4, channel=1, S=4, Stotal=8, n=2, stride=1, gen=False,
                    num_workers=0, logit_transform=True)
    return dict(seed=123, device=device, data=data,
                model=dict(latent_dim=3, hidden_features=[8], flow_hidden_features=[8]),
                training=dict(batch_size=4, n_epochs=1, ae_epochs=1, flow_epochs=1, snapshot_freq=1),
                optim=dict(lr=.001, weight_decay=.0001), sample=dict(n_gen=4, steps=4),
                evaluation=dict(n_samples=12, projections=8, split='validation'))
