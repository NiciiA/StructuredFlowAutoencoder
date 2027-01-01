"""Published references and measured, versioned checkpoint evaluations."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from experiment_audit import read_run_record, historical_pinwheel_cnf
from result_statistics import interval_text

PAPER = 'https://proceedings.iclr.cc/paper_files/paper/2026/file/f6fbaf131fa71b036d7b8c49379f3af4-Paper-Conference.pdf'
AUTHOR = 'https://github.com/edenx/StructuredFlowAutoencoder/tree/05e89071f6bae502eedfd3464fad4e8f75f506c1'
# Parentheses in Table 1 identify the VAE version of LatentFM, not an error bar.
PUBLISHED = {
 'pinwheel': {'vae':[.119], 'vampvae':[.081], 'mixture_svae':[.457], 'fm':[.025],
              'latentfm':[.496], 'latentfm_vae':[.145], 'sfa':[.024], 'mixture_sfa':[.046]},
 'mnist': {'vae':[-453.648,-85.448,63.286,.419,.039,.017,.033,.012],
           'vampvae':[-584.845,155.820,1.140,.866,.006,0.,.006,0.],
           'latentfm':[None,None,8.380,.980,.488,.381,.392,.194],
           'latentfm_vae':[-910.925,-11.192,19.631,.697,.309,.205,.152,.073],
           'sfa':[-916.901,793.262,25.589,.716,.490,.356,.394,.208],
           'sfa_deterministic':[-858.385,None,10.189,.732,.501,.379,.333,.155]},
 'mnist_mixture': {'mixture_svae':[-1133,.667,.634,.698,.161,.072],
                   'mixture_sfa':[-906,725,.779,.728,.489,.332]},
 'rnaseq': {'vae':[-40.04,26.58,.412,.257], 'latentfm':[None,5.801,.617,.457], 'sfa':[384.1,737.7,.633,.460]},
 'pendulum': {'gld_svae':[4.574,8.090], 'lds_sfa':[3.233,1.526]}}
TABLES = [
 ('Table 1 — Pinwheel','pinwheel',['w1_caption_author_scaled'],'W1: caption aggregate sampling, exact batch EMD with released rescaling'),
 ('Table 2 — MNIST continuous','mnist',['log_p_x_given_z','log_q_z_given_x','vendi_posterior_latents','posterior_predictive_ssim','latent_nmi','latent_ari','ood_nmi','ood_ari'],
  'log p(x|z), log q(z|x), latent Vendi (released code), predictive SSIM, NMI, ARI, OOD NMI, OOD ARI'),
 ('Table 3 — MNIST mixtures','mnist_mixture',['log_p_x_given_z','log_q_z_given_x','posterior_predictive_ssim',None,'class_nmi','class_ari'],
  'log p(x|z), log q(z|x), predictive SSIM, softNMI on publication scale (unsupported), class NMI, class ARI'),
 ('Table 4a — Kang RNA-seq','rnaseq',[None,None,None,None],'log q(z|x), Vendi, NMI, ARI; no matching paper-v1 RNA evaluation yet'),
 ('Table 4b — Pendulum','pendulum',[None,'rmse_z_paper_angle_velocity'],
  'observation RMSE on the publication scale (unverified, N/A), latent angle/velocity RMSE (unsupported); raw available RMSEs are listed separately below')]


def fmt(values):
    values=[v for v in values if isinstance(v,(float,int)) and math.isfinite(v)]
    if not values:return 'N/A'
    return f'{mean(values):.4g}' + (f' ± {stdev(values):.3g}' if len(values)>1 else '')


def category(model):
    if model in ('vampvae','latentfm_vae','sfa_deterministic'):return 'local paper-model reconstruction'
    if model in ('mixture_sfa_joint','lds_sfa_sampled'):return 'estimator/posterior extension'
    if model in ('vae','fm','latentfm','mixture_svae','gld_svae'):return 'local adapted baseline'
    return 'author-derived adaptation'


def pinwheel_panels(root, evaluations):
    """Common reference, axes and display counts; never pool seeds or modes."""
    import matplotlib.pyplot as plt
    import numpy as np
    groups = {}
    for record in evaluations:
        if record['dataset'] != 'pinwheel':
            continue
        path = Path(record['attempt']) / 'figures/pinwheel_samples.npz'
        if not path.exists():
            continue
        with np.load(path) as data:
            arrays = {name: data[name] for name in data.files}
        reference = hashlib.sha256(arrays['reference'].tobytes()).hexdigest()
        protocol = record['paper_protocol']
        key = (record.get('smoke_test', False), record['device'], record['seed'], reference,
               protocol.get('w1'), protocol.get('w1_normalization'), protocol['split'])
        groups.setdefault(key, []).append((record, arrays))
    figures = []
    for key, rows in groups.items():
        smoke, device, seed = key[:3]
        count = min(500, *(len(a['reference']) for _, a in rows))
        fig, axes = plt.subplots(2, len(rows) + 1, figsize=(3 * (len(rows) + 1), 6), squeeze=False)
        real = rows[0][1]['reference'][:count]
        axes[0, 0].scatter(real[:, 0], real[:, 1], c=rows[0][1]['reference_labels'][:count], cmap='tab10', s=4)
        axes[0, 0].set_title(f'Reference, n={count}')
        axes[1, 0].axis('off')
        for col, (record, arrays) in enumerate(rows, 1):
            fake, latent = arrays['generated'][:count], arrays['generated_latent'][:count]
            color = latent[:, 0] if len(latent) else None
            axes[0, col].scatter(fake[:, 0], fake[:, 1], c=color, cmap='hsv', s=4)
            axes[0, col].set_title(record['model'] + '/' + (record.get('estimator') or '-'))
            if len(latent):
                if latent.shape[1] == 1:
                    axes[1, col].hist(latent[:, 0], bins=np.linspace(-10, 10, 31), density=True)
                    axes[1, col].set(xlim=(-10, 10), ylabel='Density')
                else:
                    axes[1, col].scatter(latent[:, 0], latent[:, 1], c=color, cmap='hsv', s=4)
                    axes[1, col].set(xlim=(-10, 10), ylim=(-10, 10))
                axes[1, col].set_xlabel('Inferred latent coordinate 0 (raw)', fontsize=8)
            else:
                axes[1, col].text(.5, .5, 'No encoder', ha='center')
                axes[1, col].axis('off')
        for ax in axes[0]:
            ax.set(xlim=(-20, 20), ylim=(-20, 20), aspect='equal')
        fig.suptitle(f'Pinwheel {"SMOKE" if smoke else "FULL"}; {device}; training seed {seed}\n'
                     'Generated colour = inferred latent coordinate 0', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .93))
        suffix = hashlib.sha256(repr(key).encode()).hexdigest()[:8]
        path = root / f'paper_pinwheel_{"smoke" if smoke else "full"}_seed_{seed}_{suffix}.png'
        fig.savefig(path)
        plt.close(fig)
        figures.append(path.name)
    return figures


def write_paper_comparison(root, records=None, source_root=None):
    from make_report import group_key, label
    from run_experiments import experiment_matrix
    root=Path(root).resolve()
    source_root = Path(source_root).resolve() if source_root is not None else root
    if records is None:
        records=[read_run_record(p) for p in source_root.rglob('metrics.json') if p.parent.name.startswith('seed_')]
    records=[r for r in records if not historical_pinwheel_cnf(r['dataset'],r['model'],r.get('config',{}))]
    sources={str(Path(r['attempt']).resolve()):r for r in records if r.get('attempt')}
    latest = {}
    for path in source_root.glob('**/paper_v1/*/metrics.json'):
        r=json.loads(path.read_text())
        source=sources.get(str(Path(r['source_attempt']).resolve()))
        if source is None or source.get('checkpoint')!=r.get('checkpoint'):continue
        previous = latest.get(r['source_attempt'], {})
        if r.get('started_at', '') > previous.get('started_at', ''):
            latest[r['source_attempt']] = r
    evaluations = {key: r for key, r in latest.items() if r.get('status') == 'completed' or r.get('metrics')}
    failed = [r for r in latest.values() if r.get('status') != 'completed']
    md=['# Paper comparisons','',f'[Paper, Tables 1–4 and Appendix B]({PAPER}); [released implementation]({AUTHOR}).','',
        'Full measurements below use only `paper-v1` records. Older generic evaluations remain unchanged and are not substituted for missing paper metrics. N/A means unavailable, unmeasured or incompatible units. Nothing is an exact reproduction by default.','',
        'Table 1: 0.496 is deterministic-AE LatentFM; 0.145 is LatentFM with VAE. Parentheses are not a standard deviation. CNF-posterior automatic experiments remain excluded.','',
        'SoftNMI: literal Equation 16 has maximum 0.5; the published values exceed it. The conventional factor-two score and legacy repository score are not substituted into that column.','',
        'Pendulum: original single retains mean-history sampling. The separate sampled-history single/mean4/cross group uses identical networks/data and Equation 9. This approved extra single makes 93 full jobs, rather than 92.','']
    md += ['95% confidence intervals use independent training seeds and Student t: mean ± t(0.975,n−1) × SD/√n. '
           'Mean and sample SD remain in the measurement column. There is no CI for one seed; three-seed intervals are uncertain and may be wide.', '']
    jobs=experiment_matrix()
    for title,table,fields,description in TABLES:
        dataset='mnist' if table=='mnist_mixture' else table
        subset=[j for j in jobs if j['dataset']==dataset and (('mixture' in j['model']) if table=='mnist_mixture' else ('mixture' not in j['model']) if table=='mnist' else True)]
        md += ['## '+title,'',description+'. Values follow that column order. Each metric is aggregated only over matching training/evaluation configurations, posterior families, devices and splits.','',
               '| Model / estimator / protocol | Published | Our measured mean ± sample SD | 95% CI (n per metric) | Completed training seeds / paper-evaluated seeds | Status |',
               '|---|---|---|---|---|---|']
        for job in subset:
            model,est=job['model'],job.get('estimator')
            candidates=[r for r in records if r['dataset']==dataset and r['model']==model and r.get('estimator')==est and not r.get('smoke_test')]
            groups={}
            for r in candidates:groups.setdefault(group_key(r),[]).append(r)
            if not groups:groups={None:[]}
            for key,values in groups.items():
                measured=[evaluations[r['attempt']] for r in values if r['attempt'] in evaluations and not evaluations[r['attempt']].get('smoke_test')]
                # Include structural protocol details, never realized losses/cost scales, in grouping.
                by_protocol={}
                for r in measured:
                    p=r['paper_protocol']
                    signature=json.dumps({k:p.get(k) for k in ['protocol','seed','split','n_eval','n_generated','observations_sha256','probability_units','kmeans','w1','w1_normalization','ood_protocol','evaluation_unit','horizon']},sort_keys=True)
                    by_protocol.setdefault(signature,[]).append(r)
                if not by_protocol:by_protocol={None:[]}
                for protocol,measurements in by_protocol.items():
                    published=PUBLISHED[table].get(model)
                    if est not in (None,'single') or model in ('mixture_sfa_joint','lds_sfa_sampled'):published=None
                    paper=', '.join(fmt([v]) for v in published) if published else 'N/A (extension)'
                    ours=', '.join(fmt([r['metrics'].get(field) for r in measurements]) if field else 'N/A' for field in fields)
                    intervals = '; '.join(interval_text(measurements, field) if field else 'N/A' for field in fields)
                    name=(label(key) if key else model+'/'+(est or '-'))
                    if protocol:name+='; eval '+hashlib.sha256(protocol.encode()).hexdigest()[:8]
                    trained=len({r['seed'] for r in values if r['status']=='completed'})
                    evaluated=len({r['seed'] for r in measurements if r['status']=='completed'})
                    partial=len({r['seed'] for r in measurements if r['status']!='completed'})
                    state=category(model)+('; partial protocol match' if evaluated else '; awaiting versioned evaluation')
                    if partial:state+=f'; {partial} partial evaluations (valid metrics retained, OOD pending)'
                    if table=='rnaseq':state='eight-label CPA source retained; matching paper-protocol measurements pending'
                    md.append(f'| {name} | {paper} | {ours} | {intervals} | {trained} / {evaluated} | {state} |')
        md.append('')
    md += ['## Important protocol differences','',
           '- No author baseline source/configs are released. New VampVAE uses 50 learned pseudo-inputs; VAE-LatentFM uses learned diagonal Gaussian encoder/decoder and joint ELBO + FM in stage two. Widths, pseudo-input count and loss weight are explicit local choices. Old unit-variance VAE and frozen deterministic-AE LatentFM remain unchanged.',
           '- Pinwheel: learned aggregate posterior sampling follows the Table 1 caption; fixed-prior sampling is separately measured because the released code/appendix use it. Full evaluation uses 10,000 samples and exact 500-sample batch assignments; the mixture runner uses a different 2,500-sample batch. The released model-dependent cost rescaling is reported beside raw batch EMD. No unverified direct W1 equality is claimed.',
           '- MNIST: official held-out test images, 1,000 samples; raw torchvision EMNIST balanced test labels 0–19, without rotation, with 20-cluster k-means. The released loaders sample training pools and different counts. K-means uses seed 42 and n_init=auto. Both generated-observation and posterior-latent Vendi are retained under distinct names.',
           '- Likelihoods sum model-input coordinates and average observations. Native CNF values are Hutchinson trace estimates using the existing solvers; Gaussian values are analytic. They are not pixel-space densities with a logit Jacobian. Deterministic posterior/decoder densities remain N/A.',
           '- Mixture-SVAE has a learned diagonal Gaussian likelihood, class-conditioned Gaussian posterior and straight-through Gumbel inference; its fixed pi/constant Gaussian prior and MLP architecture are local adaptations. Mixture-SFA has a CNF likelihood, not a Gaussian observation decoder. Legacy sorted-logit conditioning and joint categorical conditioning are distinct. Default MNIST latent dimension is 32; appendix plots describe 64.',
           '- Native Mixture-SFA retains the released standard-normal logit prior and affine Gaussian component-mean map with scale 0.1; this is not an inferred Dirichlet prior. Gaussian continuous SFA retains N(0,I). No prior is refitted for these evaluation extensions.',
           '- Pendulum: released full-covariance posterior differs from the diagonal description; sampled-history correction is separate from the original mean-history model. The corrected path also transposes the layers/batch axes before concatenating recurrent context, avoiding cross-trajectory mixing in the legacy view. LDS-SFA uses the released concatenated-context MLP field rather than the described FiLM field; GLD-SVAE uses a local Gaussian MLP. Cached targets are Cartesian endpoints, not angle/velocity. No latent alignment or unit conversion is applied. Evaluation uses 300 overlapping windows from independent test trajectories; the paper does not unambiguously identify its evaluation unit.',
           '- Dataset splits, schedules and precision remain the configured project adaptations. CPU/CUDA retain float64; MPS uses float32. Native observation decoding uses dopri5 at 1e-5, with the existing midpoint fallback; removed posterior-CNF variants used 1e-8. No new precision or solver shortcut is introduced.','',
           '## Released-code audit','',
           '| Component | Released implementation / local difference |','|---|---|',
           '| Pinwheel continuous | Released CNF posterior; current main Gaussian is paper-described. Vector-field MLP has five 200-wide hidden layers; Gaussian posterior has one 200-wide hidden layer, latent dimension 1. The released input-context dimension bug was repaired earlier. |',
           '| MNIST continuous / mixtures | 32D latent, 800-wide vector-field MLP with three hidden layers and 784-wide input context; posterior and class assignment use affine heads. SiLU vector field versus appendix softplus description. Earlier mixture posterior input-dimension repair is retained. |',
           '| New baselines | Two hidden layers of width 200/800, tanh/softplus, learned diagonal Gaussian decoder; 50 VampPrior pseudo-inputs. Local AdamW, constant rate, 500/201 total epochs; VAE-LatentFM allocates 100+400 / 50+151 epochs. No author baseline implementation/config is supplied. |',
           '| Pendulum | 2D latent, two 1024-wide field layers, full-covariance Gaussian posterior with 64-wide recurrent state, two GRU layers; fixed released linear-Gaussian prior. Original trajectory caches 200/50/50 by 100 frames; model window 40, stride 1, 10x10 pixels. Corrected sampler is an extension. |',
           '| Data and budgets | Pinwheel generator scale 10, 50,000 train points. MNIST logit transform uses 0.01+0.98*x; current 54,000/6,000 split differs from released resampled pools. YAML epoch/batch budgets are retained; unified epoch scheduler cadence and deferred diagnostic plots are earlier recorded adaptations. Actual update counts and checkpoint progress remain in the normal summary. Kang retains all eight official labels; its B-only OOD split is not an all-class clustering test. |','',
           '## Samples, latent plots and estimator diagnostics','',
           'Estimator loss/gradient variances are compared within ONE parameter fingerprint, fixed minibatch/source/time and SCFM-only loss. Cross can be negative. Straight-through categorical gradients are biased relaxations; independent forward draws do not make them unbiased categorical gradients. Small repeat counts are execution diagnostics, not evidence of superiority.','']
    for r in evaluations.values():
        scope='SMOKE — execution only' if r.get('smoke_test') else 'FULL'
        md.append(f"- {scope}: {r['dataset']}/{r['model']}/{r.get('estimator') or '-'}, seed {r['seed']}")
        md.append(f"  - Parameters: {r.get('parameter_count', 'N/A')}; recorded training time: {r.get('train_seconds', 'N/A')} seconds (includes validation/callback I/O).")
        metrics = r.get('metrics', {})
        if r['dataset'] == 'pendulum':
            md.append('  - Separate raw RMSEs (not publication-scale comparisons): ' + ', '.join(
                f'{name}={fmt([metrics.get(name)])}' for name in
                ['rmse_x_pixel', 'rmse_x_released_reduction', 'rmse_z_cartesian_raw']))
        if r['dataset'] == 'mnist':
            md.append('  - Distinct Vendi measurements: ' + ', '.join(
                f'{name}={fmt([metrics.get(name)])}' for name in
                ['vendi_generated_observations', 'vendi_posterior_latents']))
        for figure in r.get('figures',[]):
            p=Path(figure)
            if p.exists():
                import os
                md.append(f"  - [{p.stem}]({os.path.relpath(p, root)})")
        comparison=r.get('estimator_comparison')
        if comparison:
            md += ['',f"Parameter fingerprint `{comparison['parameter_fingerprint'][:16]}`; {comparison['repeats']} repeats; {comparison['posterior_history'] or 'non-sequential'}. Blank variance cells are not fabricated.",'',
                   '| Estimator | Mean SCFM loss | Loss variance | Mean-coordinate gradient variance |','|---|---|---|---|']
            for est,s in comparison['estimators'].items():
                md.append(f"| {est} | {s['loss_mean']:.5g} | {s['loss_variance']:.5g} | {s['gradient_variance']:.5g} |")
            md.append('')
    if not evaluations:md += ['No versioned checkpoint evaluations yet. The normal runner evaluates compatible completed checkpoints without retraining.','']
    for figure in pinwheel_panels(root, evaluations.values()):
        md += ['', f'[Figure 1-style common-axis comparison]({figure})', '']
    if failed:
        md += ['## Evaluation retries','']
        for r in failed:md.append(f"- {r['dataset']}/{r['model']} seed {r['seed']}: {r.get('error','failed').splitlines()[0]}. Existing training/checkpoint remains available.")
    from reproduction_notes import reproduction_notes
    md += ['', reproduction_notes(records), '']
    root.mkdir(parents=True,exist_ok=True)
    (root/'paper_comparison.md').write_text('\n'.join(md)+'\n')
