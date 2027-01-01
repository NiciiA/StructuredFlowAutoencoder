"""Plain-language source/configuration audit, without inferring causes from scores."""
from collections import defaultdict


def reproduction_notes(records):
    from make_report import group_key, label
    from result_statistics import seed_interval
    lines = ['## Why results may differ from the paper', '',
             'Verified differences are listed below. They are not proof that any one difference caused a score gap. '
             'The reference is the [paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/f6fbaf131fa71b036d7b8c49379f3af4-Paper-Conference.pdf) '
             'and the [released authors’ code](https://github.com/edenx/StructuredFlowAutoencoder/tree/05e89071f6bae502eedfd3464fad4e8f75f506c1).', '',
             '**Verified configuration and protocol differences**', '',
             '- Our baselines are local MLP reconstructions; author baseline code is not released. Their widths, decoder variance assumptions and two-stage loss weights are recorded choices, not exact reproductions.',
             '- Main Pinwheel SFA uses the Gaussian posterior described in the paper. The released Pinwheel YAML selects a posterior CNF. Historical CNF results remain separate and are excluded from automatic training.',
             '- MNIST uses a fixed 54,000/6,000 split of the official training pool and a separate official test set. The released loader instead resamples class-wise pools. Preprocessing stays in logit space. The native field uses SiLU; the appendix describes softplus.',
             '- Native observation integration uses dopri5 at 1e-5, with the existing midpoint fallback. Baseline flows use midpoint with configured steps. The solver study below explicitly changes inference only; it never changes training weights or settings.',
             '- Generic raw-coordinate Pinwheel W1 differs from the released batch-wise, model-dependent cost rescaling. Paper-v1 saves these definitions separately. MNIST latent Vendi and generated-observation Vendi are distinct quantities. Sample counts, splits and metric definitions must match before comparing numbers.',
             '- Our eight-label Kang source includes generic T cells. The prose says seven, while Figure 5 labels 0–7 and the official CPA file has eight. The existing split_B OOD set contains stimulated B cells only, so OOD clustering scores do not measure separation of all cell types.',
             '- Pendulum uses the released full-covariance posterior and a concatenated-context field, whereas the paper describes diagonal covariance and a FiLM field. The legacy mean-history and corrected sampled-history samplers are kept separate. Cached targets are Cartesian endpoints, not angle/angular velocity.',
             '- CPU/CUDA retain float64 and MPS uses float32. The unified runner’s corrected epoch scheduler cadence and deferred plotting are recorded adaptations. Do not infer training-budget equality from model names alone.', '',
             'Pinwheel Gaussian SFA is configured for 1,000 epochs; the local baselines use 500 total epochs. '
             'They therefore do not have equal training budgets. The main seed list is 123/124/125; '
             'the new sensitivity study starts with 123. The paper’s actual training-seed list is not established by the released default alone.', '',
             '**Saved full configurations and measurements**', '',
             'These are generic full-run measurements, not substituted paper-v1 values. Different protocols remain separate.', '',
             '| Model / estimator / device / protocol | Completed seeds | Latent dimensions | Epoch budgets | Batch sizes | Generic measured mean ± SD |',
             '|---|---|---|---|---|---|']
    groups = defaultdict(list)
    for r in records:
        if r.get('status') == 'completed' and not r.get('smoke_test'):
            groups[group_key(r)].append(r)
    for key, rows in sorted(groups.items()):
        configs = [r.get('config', {}) for r in rows]
        dims = sorted({str(c.get('flow', {}).get('z_dim', c.get('model', {}).get('latent_dim', 'N/A'))) for c in configs})
        budgets = sorted({str((c.get('training', {}).get('ae_epochs'), c.get('training', {}).get('flow_epochs')))
                          if key[1] in ('latentfm', 'latentfm_vae') else str(c.get('training', {}).get('n_epochs', 'N/A')) for c in configs})
        batches = sorted({str(c.get('training', {}).get('batch_size', 'N/A')) for c in configs})
        measured = sorted({k for r in rows for k in ['posterior_predictive_ssim', 'latent_nmi', 'latent_ari', 'rmse_z_raw', 'w1_empirical', 'generated_vendi']
                           if r.get('metrics', {}).get(k) is not None})
        scores = []
        for field in measured:
            stats = seed_interval(rows, field)
            value = f"{stats['mean']:.4g}" + (f" ± {stats['sd']:.3g}" if stats['sd'] is not None else ' (exploratory)')
            scores.append(field + '=' + value)
        lines.append('| ' + ' | '.join([label(key), str(sorted({r['seed'] for r in rows})), ', '.join(dims),
                                       ', '.join(budgets), ', '.join(batches), '; '.join(scores) or 'not measured']) + ' |')
    if not any(r.get('dataset') == 'mnist' and not r.get('smoke_test') and r.get('status') == 'completed' for r in records):
        lines += ['', 'There is no completed full MNIST fit in this results folder. Smoke scores cannot establish a full-training SSIM or NMI discrepancy.']
    lines += ['', '**Unresolved issues and possible explanations**', '',
              'MNIST SSIM and NMI gaps are not established as implementation bugs or fixed here. Different splits, decoder assumptions, posterior collapse, training variation and metric conventions are possible explanations; none is asserted as the cause. '
              'The classifier adds a separate supervised readout of frozen features and cannot diagnose generation quality by itself. '
              'Pendulum publication-scale observation RMSE and angle/velocity RMSE remain unverified; raw Cartesian or pixel errors are not substitutes. '
              'EMNIST download or OOD failures remain failures until a successful saved evaluation exists. '
              'One-seed sensitivity results are exploratory, and repeated solver runs are not independent training seeds.']
    return '\n'.join(lines)
