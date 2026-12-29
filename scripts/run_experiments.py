"""Sequential calls to the project's existing training and checkpoint evaluation CLIs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src_sfa'))
import numpy as np
import torch
import yaml

from compat import select_device
from experiment_audit import dataset_details, training_schedule, save_plan, posterior_family, read_run_record, file_hash


PAPER = 'https://proceedings.iclr.cc/paper_files/paper/2026/file/f6fbaf131fa71b036d7b8c49379f3af4-Paper-Conference.pdf'
AUTHOR_REVISION = '05e89071f6bae502eedfd3464fad4e8f75f506c1'


def experiment_matrix():
    jobs = []
    for dataset in ['pinwheel', 'mnist']:
        for model in ['vae', 'fm', 'latentfm']:
            jobs.append(dict(dataset=dataset, model=model, runner=f'{dataset}_{model}', config=f'{dataset}_{model}.yml'))
        for model in ['vampvae', 'latentfm_vae']:
            jobs.append(dict(dataset=dataset, model=model, runner=f'{dataset}_{model}', config=f'{dataset}_{model}.yml'))
        if dataset == 'mnist':
            jobs.append(dict(dataset=dataset, model='sfa_deterministic', runner='mnist_sfa_deterministic',
                             config='mnist_deterministic.yml', estimator='single'))
        for estimator in ['single', 'mean4', 'cross']:
            config = 'pinwheel_gaussian.yml' if dataset == 'pinwheel' else 'mnist.yml'
            jobs.append(dict(dataset=dataset, model='sfa', runner=dataset, config=config, estimator=estimator))
        jobs.append(dict(dataset=dataset, model='mixture_svae', runner=f'{dataset}_mixture_svae', config=f'{dataset}_mixture_svae.yml'))
        source = 'pinwheel_discrete.yml' if dataset == 'pinwheel' else 'mnist.yml'
        jobs.append(dict(dataset=dataset, model='mixture_sfa', runner=f'{dataset}_mixture', config=source, estimator='single'))
        for estimator in ['single', 'mean4', 'cross']:
            jobs.append(dict(dataset=dataset, model='mixture_sfa_joint', runner=f'{dataset}_mixture', config=source,
                             estimator=estimator, posterior_conditioning='categorical'))
    for model in ['vae', 'fm', 'latentfm']:
        jobs.append(dict(dataset='rnaseq', model=model, runner=f'hvg_{model}', config=f'hvg_{model}.yml'))
    jobs.append(dict(dataset='rnaseq', model='sfa', runner='hvg', config='hvg.yml', estimator='single'))
    for model in ['vae', 'fm', 'latentfm', 'gld_svae']:
        jobs.append(dict(dataset='pendulum', model=model, runner=f'pendulum_{model}', config=f'pendulum_{model}.yml'))
    jobs.append(dict(dataset='pendulum', model='lds_sfa', runner='pendulum', config='pendulum.yml', estimator='single'))
    for estimator in ['single', 'mean4', 'cross']:
        jobs.append(dict(dataset='pendulum', model='lds_sfa_sampled', runner='pendulum',
                         config='pendulum_sampled.yml', estimator=estimator))
    return jobs


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def source_hash():
    files = sorted(p for directory in ['src_sfa', 'models', 'dataloader'] for p in (ROOT / directory).glob('*.py'))
    digest = hashlib.sha256()
    for path in files + [Path(__file__), ROOT / 'scripts/experiment_audit.py']:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def smoke_files(root, dataset):
    """Explicit smoke-only fixtures; full runs never substitute these for data."""
    if dataset == 'rnaseq':
        import anndata as ad
        import pandas as pd
        path = root / 'rnaseq'
        path.mkdir(parents=True, exist_ok=True)
        file = path / 'kang_normalized_hvg.h5ad'
        if not file.exists():
            x = np.log1p(np.random.default_rng(42).gamma(2, 1, (80, 16))).astype('float32')
            obs = pd.DataFrame(dict(cell_type=[f'fixture_type_{i % 7}' for i in range(80)],
                                    split_B=['train'] * 48 + ['valid'] * 16 + ['ood'] * 16),
                               index=[f'fixture_cell_{i}' for i in range(80)])
            ad.AnnData(x, obs=obs).write_h5ad(file)
        return dict(root=str(path), size=16)
    if dataset == 'pendulum':
        from dataloader.Pendulum import Pendulum
        path = root / 'pendulum' / 'data'
        for directory, count, seed in [(path, 4, 41), (Path(str(path) + '_test'), 3, 42), (path.parent / 'final_test', 2, 43)]:
            directory.mkdir(parents=True, exist_ok=True)
            file = directory / 'pendulum.npz'
            if not file.exists():
                params = Pendulum.pendulum_default_params()
                params[Pendulum.LENGTH_KEY], params[Pendulum.FRICTION_KEY] = .12, .001
                simulator = Pendulum(10, observation_mode=Pendulum.OBSERVATION_MODE_LINE,
                                     transition_noise_std=0., observation_noise_std=1e-5,
                                     seed=seed, pendulum_params=params, state_dim=2)
                images, targets, _, _ = simulator.sample_data_set(count, 8, full_targets=False)
                np.savez_compressed(file, data=images[:, :, None], states=targets)
        return dict(root=str(path), val_root=str(path) + '_test', test_root=str(path.parent / 'final_test'),
                    samplesize=4, test_samplesize=3, test_count=2, S=4, Stotal=8)
    return {}


def prepare_config(job, seed, args):
    with (ROOT / 'configs' / job['config']).open() as handle:
        config = yaml.safe_load(handle)
    config['seed'] = seed
    data, training = config['data'], config['training']
    # Checkpoint evaluation below owns predictive samples, plots and metrics.
    # Training/validation objectives and the full optimizer budget are retained.
    training['snapshot_sampling'] = False
    # Native manual optimization calls the scheduler once per epoch. Its wrapper
    # must therefore also count epoch calls, rather than batches per epoch.
    training['epoch_scheduler'] = True
    config.setdefault('evaluation', dict(n_samples=512, projections=128))
    evaluation = config['evaluation']
    evaluation['split'] = args.split
    evaluation['seed'] = 123
    evaluation['n_samples'] = args.eval_samples or dict(pinwheel=5000, mnist=1000, rnaseq=500, pendulum=300)[job['dataset']]
    evaluation['projections'] = 128
    if job['dataset'] == 'mnist':
        data.pop('validation_seed', None)
        data.update(train_validation_seed=123, full_training_pool=not args.smoke,
                    train_count=54000, validation_count=6000, test_count=10000)
        if not args.smoke:
            data.update(samplesize=5400, test_samplesize=600)
    if job['dataset'] == 'pinwheel':
        data['independent_test'] = True
        path = args.output.resolve() / '_data' / 'pinwheel' / f'seed_{seed}'
        data['root'] = str(path)
    if job['dataset'] == 'rnaseq':
        data.update(dataset='RNA', root=str(args.data_root), label_key='cell_type', split_key='split_B',
                    train_split='train', val_split='valid', test_split='ood', logit_transform=False)
        config['model']['cnn'] = False
        if not args.smoke and data['size'] != 5000:
            raise ValueError('Full Kang experiments require exactly 5,000 HVGs')
    if job['dataset'] == 'pendulum':
        data['root'] = str(args.data_root)
        data['val_root'] = str(args.data_root) + '_test'
        if args.pendulum_test_root is not None:
            data['test_root'] = str(args.pendulum_test_root)
        if not data.get('test_root'):
            data['test_root'] = str(args.data_root) + '_final_test'
        data.setdefault('test_count', data['test_samplesize'])
        data.setdefault('logit_transform', True)
        data.setdefault('channel', 1)
        data['batch_major'] = True
        data['state_names'] = ['cartesian_x', 'cartesian_y']
    if 'estimator' in job:
        config['scfm_estimator'] = job['estimator']
    if 'posterior_conditioning' in job:
        config['flow']['posterior_conditioning'] = job['posterior_conditioning']
    elif job['model'] == 'mixture_sfa':
        config['flow']['posterior_conditioning'] = 'logits'
    if args.smoke:
        # These are explicit reduced-budget comparisons, never paper results.
        training.update(batch_size=8, snapshot_sampling=False)
        if job['dataset'] in ('pinwheel', 'mnist'):
            data.update(samplesize=8, test_samplesize=4)
        if job['dataset'] == 'mnist':
            data.update(train_count=80, validation_count=40)
        if 'ngf' in config['model']:
            config['model']['ngf'] = 16
        if 'flow' in config:
            config['flow']['ngf'] = 16
        if 'hidden_features' in config['model']:
            config['model']['hidden_features'] = [32, 32]
        if 'flow_hidden_features' in config['model']:
            config['model']['flow_hidden_features'] = [32, 32]
        if job['model'] == 'gld_svae':
            config['model']['context_dim'] = 16
        try:
            data.update(smoke_files(args.output.resolve() / '_smoke_fixtures', job['dataset']))
            if job['dataset'] == 'pendulum' and data.get('test_root'):
                evaluation['split'] = args.split
        except ImportError as error:
            # Still attempt the job: its own log records the missing data/dependency.
            config['smoke_fixture_error'] = str(error)
        config['sample'].update(n_gen=16, steps=4)
        evaluation.update(n_samples=args.eval_samples or 16, projections=8)
        if job['model'] in ('vae', 'fm', 'latentfm', 'vampvae', 'latentfm_vae', 'mixture_svae', 'gld_svae'):
            training.update(batch_size=16, n_epochs=1, ae_epochs=1, flow_epochs=1)
    config['experiment_protocol'] = {
        'paper': PAPER, 'exact_reproduction': False,
        'author_revision': AUTHOR_REVISION,
        'budget_source': config.get('budget_source', 'Author YAML '+job['config'] if job['model'] in ('sfa', 'sfa_cnf', 'sfa_deterministic', 'mixture_sfa', 'mixture_sfa_joint', 'lds_sfa', 'lds_sfa_sampled') else 'Local baseline matched to the corresponding author schedule; architecture adaptations documented.'),
        'budget_unit': 'epochs; legacy n_iters is unused by these Lightning runners',
        'mode': 'smoke' if args.smoke else 'full',
        'synthetic_fixture': args.smoke and job['dataset'] in ('rnaseq', 'pendulum'),
        'deviations': deviations(job, args.smoke),
    }
    return config


def deviations(job, smoke):
    notes = ['Amortized local implementation; exact reproduction is not claimed.',
             'Observable-space metrics and parameter counts are measured; losses across model families are not ranked.',
             'Unified runs defer legacy in-training sample/likelihood plots to explicit checkpoint evaluation; optimizer budgets are unchanged.']
    notes.append('Unified manual WarmUpScheduler uses len_loader=1 for its once-per-epoch calls; released code divided epochs by a per-class batch count before advancing cosine. This corrected epoch cadence is an explicit adaptation; standalone defaults remain available.')
    if job['dataset'] == 'mnist':
        notes.append('Proposal split: all 60,000 official training images partitioned into 54,000 train / 6,000 validation; official 10,000 test images untouched. Author loader instead resampled 5,000/class for training and 300/class from test for validation. Fixed 1,000-image final comparison subset.')
    if job['dataset'] == 'pinwheel':
        notes.append('Final synthetic test draws are independent; empirical W1 uses original repository coordinate units.')
        if job['model'] == 'sfa':
            notes.append('Pinwheel uses the direct Gaussian posterior described in Appendix B.1; the released CNF configuration is retained separately as sfa_cnf.')
    if job['model'] == 'mixture_svae':
        notes.append('Fixed pi=Dirichlet prior mean; fixed component Gaussian constants are explicit config choices, not specified by the appendix. Hard straight-through Gumbel reconstruction gradients.')
    if job['model'] == 'mixture_sfa_joint':
        notes.append('Opt-in joint categorical/continuous conditioning retains class identity. Legacy Mixture-SFA instead conditions on sorted deterministic logits.')
    if job.get('estimator') in ('mean4', 'cross') and 'mixture' in job['model']:
        notes.append('Entropy regularizer scale uses mean per-draw squared residual energy; the cross SCFM term itself is never clipped.')
    if job['dataset'] == 'pendulum':
        notes.append('Independent test trajectory cache required for test evaluation; no validation-to-test fallback. Full source length 100, model windows 40, 10x10 observations, 2D states are retained from author YAML.')
        notes.append('Batch-major source windows are transposed explicitly for LDS-SFA. Raw latent RMSE has no post-hoc alignment; current cache states are Cartesian endpoints, not angle/velocity.')
        notes.append('Paper RMSE reduction/units are not fully specified; pixel RMSE and the repository reduction are saved separately.')
    if job['model'] in ('vae', 'latentfm', 'fm'):
        notes.append('Simple two-layer baselines use the matching SFA width (200/800/800/1024); budgets are explicit local adaptations, not unpublished author baseline settings.')
    if job['model'] in ('vampvae', 'latentfm_vae', 'sfa_deterministic'):
        notes.append('Paper-described model reconstructed locally; author baseline code/configuration is not released. Architecture/budget choices are explicit adaptations.')
    if job['model'] == 'lds_sfa_sampled':
        notes.append('Sample-history posterior correction; matched single/mean4/cross trajectories. Original mean-history single remains a separate legacy experiment.')
    if smoke:
        notes.append('Smoke budget only. RNA/Pendulum use labeled synthetic fixtures when selected; no scientific performance conclusion.')
    return notes


def run_command(command, log, env):
    with Path(log).open('w') as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = Path(log).read_text(errors='replace')[-6000:]
        raise RuntimeError(f'Command exited {result.returncode}: {command}\n{tail}')


def training_curves(log_dir, destination):
    import csv
    import matplotlib.pyplot as plt
    destination.mkdir(parents=True, exist_ok=True)
    last = {}
    for stage, root in [('autoencoder', log_dir / 'autoencoder'), ('final', log_dir)]:
        files = sorted(root.glob('metrics/version_*/metrics.csv'))
        if not files:
            continue
        with files[-1].open() as handle:
            rows = list(csv.DictReader(handle))
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, alternatives in [('train', ['train_loss_epoch', 'train_loss', 'train_loss_step']),
                                   ('validation', ['val_loss', 'val_loss_epoch', 'val_loss_step'])]:
            column = next((key for key in alternatives if any(row.get(key) for row in rows)), None)
            if column is None:
                continue
            points = [(float(row.get('step') or 0), float(row[column])) for row in rows if row.get(column)]
            ax.plot(*zip(*points), marker='.', label=name)
            if stage == 'final':
                value = points[-1][1]
                last[f'last_{name}_loss'] = value if math.isfinite(value) else None
                if any(not math.isfinite(value) for _, value in points):
                    last['training_history_warning'] = 'Non-finite objective values occurred during training; the selected checkpoint is evaluated separately. Undefined history endpoints are null.'
        ax.set(xlabel='Optimizer step', ylabel='This stage objective', title=f'{stage} training / validation')
        ax.legend()
        fig.tight_layout()
        fig.savefig(destination / f'loss_{stage}.png', dpi=140)
        plt.close(fig)
    return last


def run_directory(job, seed, args):
    # Historical pinwheel/sfa directories contain CNF runs and remain untouched.
    name = 'sfa_gaussian' if job['dataset'] == 'pinwheel' and job['model'] == 'sfa' else job['model']
    directory = args.output / ('smoke' if args.smoke else 'full') / job['dataset'] / name
    if 'estimator' in job:
        directory /= job['estimator']
    return directory / f'seed_{seed}'


def next_attempt(directory):
    numbers = [int(path.name.split('_')[-1]) for path in directory.glob('attempt_*') if path.name.split('_')[-1].isdigit()]
    return directory / f'attempt_{max(numbers, default=0) + 1:03d}'


def train_command(job, seed, device, attempt, smoke):
    command = [sys.executable, str(ROOT / 'src_sfa/main.py'), '--config', str((attempt / 'effective.yml').resolve()),
               '--runner', job['runner'], '--seed', str(seed), '--device', str(device),
               '--exp', str((attempt / 'exp').resolve()), '--ni', '--record-comparison', '--defer-evaluation']
    if smoke:
        command.append('--smoke-test')
    return command


def job_seeds(job, args):
    seeds = args.seeds or [123, 124, 125]
    return seeds[:1] if args.smoke or job['dataset'] not in ('pinwheel', 'mnist') else seeds


def evaluation_command(job, seed, device, attempt, config, checkpoint, smoke, paper=False):
    count = (16 if smoke else dict(pinwheel=10000, mnist=1000, pendulum=300).get(job['dataset'], config['evaluation']['n_samples'])) if paper else config['evaluation']['n_samples']
    command = [sys.executable, str(ROOT / 'src_sfa/compare.py'), '--output', str((attempt / 'evaluation.csv').resolve()),
               '--seed', str(config['evaluation'].get('seed', seed)), '--max-samples', str(count),
               '--n-gen', str(count), '--projections', str(config['evaluation']['projections']),
               '--split', config['evaluation']['split'], '--figures-dir', str((attempt / 'figures').resolve()),
               '--diagnostics', '--gradient-repeats', str(4 if smoke else 8 if paper else 16)]
    if paper:
        command.append('--paper-evaluation')
        if smoke:
            command.append('--paper-smoke')
    if job['model'] in ('vae', 'fm', 'latentfm', 'vampvae', 'latentfm_vae', 'mixture_svae', 'gld_svae'):
        command.extend(['--checkpoints', checkpoint])
    else:
        command.extend(['--sfa-checkpoint', checkpoint, '--sfa-config', str((attempt / 'effective.yml').resolve()), '--sfa-runner', job['runner']])
    return command


def run_paper_evaluation(job, seed, args, device, base):
    """Evaluate an existing fit into new files; never replace its measured results."""
    if not getattr(args, 'paper_evaluation', False) or job['dataset'] == 'rnaseq':
        return 'skipped'
    from paper_evaluation import PROTOCOL
    evaluation_code = hashlib.sha256(b''.join((ROOT / 'src_sfa' / name).read_bytes()
                                    for name in ['paper_evaluation.py', 'scfm.py', 'compare.py'])).hexdigest()
    signature = dict(protocol=PROTOCOL, checkpoint_sha256=file_hash(base['checkpoint']),
                     config=base['config'], smoke=args.smoke, evaluation_code=evaluation_code)
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    root = Path(base['attempt']) / 'paper_v1' / key
    root.mkdir(parents=True, exist_ok=True)
    record_file = root / 'metrics.json'
    if record_file.exists() and json.loads(record_file.read_text()).get('status') == 'completed':
        return 'skipped'
    attempt = next_attempt(root)
    attempt.mkdir()
    (attempt / 'effective.yml').write_text(yaml.safe_dump(base['config'], sort_keys=False))
    record = dict(base, status='running', metrics={}, source_attempt=base['attempt'],
                  attempt=str(attempt.resolve()), evaluation_protocol=PROTOCOL,
                  paper_evaluation_signature=key,
                  paper_evaluation_code_hash=source_hash(), stage='paper_evaluation', started_at=timestamp())
    write_json(record_file, record)
    command = evaluation_command(job, seed, device, attempt, base['config'], base['checkpoint'], args.smoke, paper=True)
    record['evaluation_command'] = command
    print(f"  Paper evaluation only: {job['dataset']}/{job['model']}/{job.get('estimator', '-')} seed {seed}", flush=True)
    try:
        run_command(command, attempt / 'evaluate.log', dict(os.environ, SFA_DEVICE=str(device)))
        row = json.loads((attempt / 'evaluation.json').read_text())[0]
        record.update(status='completed', metrics=row['metrics'], paper_protocol=row['protocol'],
                      estimator_comparison=row.get('estimator_comparison'), figures=row.get('figures', []))
        if row['protocol'].get('ood_status') == 'blocked':
            record.update(status='failed', error='OOD data blocked: ' + row['protocol']['ood_error'])
            print('  Valid ID metrics saved; OOD data unavailable. Evaluation-only retry remains pending.', flush=True)
    except Exception as error:
        record.update(status='failed', error=str(error))
        print('  Paper evaluation failed; completed training is preserved:', str(error).splitlines()[0], flush=True)
    record['completed_at'] = timestamp()
    write_json(attempt / 'metrics.json', record)
    write_json(record_file, record)
    return record['status']


def resolved_plan(jobs, args, device):
    entries = []
    code_hash = source_hash()
    for job in jobs:
        for seed in job_seeds(job, args):
            try:
                config = prepare_config(job, seed, args)
                facts = dataset_details(json.dumps(config['data'], sort_keys=True), args.smoke)
                schedule = training_schedule(job, config)
            except Exception as error:
                config = yaml.safe_load((ROOT / 'configs' / job['config']).read_text())
                facts = dict(blockers=[str(error)], train_samples=None, dimensions=None)
                schedule = dict(epochs={}, batch_size=config['training']['batch_size'], source='Configuration blocked: '+str(error))
            attempt = next_attempt(run_directory(job, seed, args))
            entries.append(dict(job=job, seed=seed, device=str(device), code_hash=code_hash, config=config, data=facts, schedule=schedule,
                                posterior_family=posterior_family(job['model'], config),
                                output_directory=str(run_directory(job, seed, args)),
                                train_command=train_command(job, seed, device, attempt, args.smoke),
                                paper_evaluation_command=evaluation_command(job, seed, device, attempt, config,
                                    '<existing or selected checkpoint>', args.smoke, paper=True)
                                    if not facts['blockers'] and job['dataset'] != 'rnaseq' else None,
                                evaluation_command=evaluation_command(job, seed, device, attempt, config, '<checkpoint selected by validation during training>', args.smoke) if not facts['blockers'] else None))
    return entries


def run_job(job, seed, args, device, code_hash):
    config_error = None
    try:
        config = prepare_config(job, seed, args)
    except Exception as error:
        config, config_error = {}, error
    audit = dataset_details(json.dumps(config['data'], sort_keys=True), args.smoke) if config else dict(blockers=[])
    identity = dict(job=job, config=config, seed=seed, device=str(device), code_hash=code_hash, smoke=args.smoke,
                    data_sources=audit.get('sources', {}))
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = run_directory(job, seed, args)
    directory.mkdir(parents=True, exist_ok=True)
    record_file = directory / 'metrics.json'
    previous_file = record_file
    if not previous_file.exists() and job['dataset'] == 'pinwheel' and job['model'] == 'sfa_cnf':
        previous_file = args.output / ('smoke' if args.smoke else 'full') / 'pinwheel/sfa' / job['estimator'] / f'seed_{seed}/metrics.json'
    previous = read_run_record(previous_file) if previous_file.exists() else {}
    compatible = previous.get('identity_hash') == identity_hash or (previous.get('config') == config and previous.get('device') == str(device)
                  and previous.get('smoke_test') == args.smoke and previous.get('seed') == seed
                  and previous.get('dataset') == job['dataset'] and previous.get('model') == job['model']
                  and previous.get('estimator') == job.get('estimator')
                  and previous.get('dataset_audit', {}).get('sources', {}) == audit.get('sources', {}))
    if (not args.force and previous.get('status') == 'completed' and compatible
            and Path(previous.get('checkpoint', '')).is_file()):
        print(f"SKIP completed: {job['dataset']}/{job['model']}/{job.get('estimator', '-')}/seed_{seed}", flush=True)
        return run_paper_evaluation(job, seed, args, device, previous)
    attempt = next_attempt(directory)
    attempt.mkdir()
    config_path = attempt.resolve() / 'effective.yml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    write_json(directory / 'config.json', config)
    record = dict(dataset=job['dataset'], model=job['model'], estimator=job.get('estimator'), seed=seed,
                  device=str(device), status='running', smoke_test=args.smoke, identity_hash=identity_hash,
                  config=config, started_at=timestamp(), attempt=str(attempt.resolve()), metrics={},
                  exact_reproduction=False, deviations=config.get('experiment_protocol', {}).get('deviations', []))
    record['dataset_audit'] = audit
    record['code_hash'] = code_hash
    record['posterior_family'] = posterior_family(job['model'], config)
    record['posterior_conditioning'] = config.get('flow', {}).get('posterior_conditioning')
    baseline = 'svae' in job['model'] or job['model'] in ('vae', 'fm', 'latentfm', 'vampvae', 'latentfm_vae')
    summary_name = 'summary.json' if baseline else 'comparison_summary.json'
    previous_log = Path(previous.get('attempt', directory)) / 'exp/logs' / job['runner']
    if previous.get('checkpoint') and Path(previous['checkpoint']).is_file():
        previous_log = Path(previous['checkpoint']).parent
    reuse_training = False
    if not args.force and compatible and (previous_log / summary_name).is_file():
        saved_summary = json.loads((previous_log / summary_name).read_text())
        saved_checkpoint = saved_summary.get('checkpoint') or str(previous_log / 'last.ckpt')
        saved_progress = saved_summary.get('phase_progress') or {job['model']: saved_summary.get('progress', {})}
        expected = training_schedule(job, config)['epochs']
        reuse_training = Path(saved_checkpoint).is_file() and all(
            (saved_progress.get(stage, {}).get('epochs_completed') == epochs and saved_progress[stage].get('stop_reason') == 'max_epochs')
            or (args.smoke and saved_progress.get(stage, {}).get('stop_reason') == 'max_steps' and saved_progress[stage].get('optimizer_steps_completed', 0) >= 2)
            for stage, epochs in expected.items())
        if reuse_training:
            record.update(training_reused_from=str(previous_log), training_code_hash=previous.get('training_code_hash', previous.get('code_hash')),
                          training_started_at=previous.get('training_started_at'), training_completed_at=previous.get('training_completed_at'))
    write_json(record_file, record)
    started = time.perf_counter()
    command = train_command(job, seed, device, attempt, args.smoke)
    record['train_command'] = command
    env = dict(os.environ, SFA_DEVICE=str(device))
    print(f"RUN {job['dataset']}/{job['model']}/{job.get('estimator', '-')}/seed_{seed}", flush=True)
    try:
        if config_error is not None:
            record['stage'] = 'configuration'
            raise config_error
        record['stage'] = 'dataset'
        if audit['blockers']:
            raise RuntimeError('; '.join(audit['blockers']))
        if job['dataset'] == 'pinwheel':
            Path(config['data']['root']).mkdir(parents=True, exist_ok=True)
            Path(config['data']['root'] + '_test').mkdir(parents=True, exist_ok=True)
        record['stage'] = 'training'
        log_dir = previous_log if reuse_training else attempt / 'exp/logs' / job['runner']
        if reuse_training:
            print('  Reusing completed training checkpoint; evaluation only', flush=True)
        else:
            record['training_started_at'] = timestamp()
            write_json(record_file, record)
            run_command(command, attempt / 'train.log', env)
            record['training_completed_at'] = timestamp()
        summary_path = log_dir / summary_name
        summary = json.loads(summary_path.read_text())
        checkpoint = summary.get('checkpoint')
        if not checkpoint or not Path(checkpoint).is_file():
            checkpoint = str((log_dir / 'last.ckpt').resolve())
        if not Path(checkpoint).is_file():
            raise FileNotFoundError('Training did not save a checkpoint')
        record.update(checkpoint=checkpoint, train_seconds=summary['training_seconds'],
                      parameter_count=summary['parameters'], stage_seconds=summary.get('phase_seconds'),
                      memory=summary.get('phase_memory', {k: summary.get(k) for k in ['peak_device_memory_bytes', 'mps_allocated_after_bytes']}),
                      effective_training_config=summary.get('config', config))
        record['training_progress'] = summary.get('phase_progress') or {job['model']: summary.get('progress', {})}
        if not args.smoke:
            for stage, epochs in training_schedule(job, config)['epochs'].items():
                progress = record['training_progress'].get(stage, {})
                if progress.get('epochs_completed') != epochs or progress.get('stop_reason') != 'max_epochs':
                    raise RuntimeError(f'Incomplete training budget at {stage}: expected {epochs} epochs, observed {progress}')
        record['stage'] = 'evaluation'
        write_json(attempt / 'metrics.json', record)
        write_json(record_file, record)
        command = evaluation_command(job, seed, device, attempt, config, checkpoint, args.smoke)
        record['evaluation_command'] = command
        run_command(command, attempt / 'evaluate.log', env)
        row = json.loads((attempt / 'evaluation.json').read_text())[0]
        metadata = {'model', 'checkpoint', 'parameters', 'training_seconds', 'training_seed', 'timing_scope',
                    'training_device', 'configured_training_epochs', 'training_samples_per_class',
                    'validation_samples_per_class', 'split_manifest', 'dataset', 'evaluation_seed',
                    'n_eval', 'n_gen', 'evaluation_split', 'evaluation_fingerprint', 'projections'}
        record['metrics'] = {key: value for key, value in row.items() if key not in metadata}
        record['evaluation'] = {key: row.get(key) for key in metadata}
        record['metrics'].update(training_curves(log_dir, attempt / 'figures'))
        record['figures'] = [str(p.resolve()) for p in sorted((attempt / 'figures').glob('*.png'))]
        # A non-finite metric makes this evaluation fail, rather than producing
        # an invalid completion record that stops independent jobs afterward.
        json.dumps(record, allow_nan=False)
        record['status'], record['stage'] = 'completed', 'completed'
        print('  completed', flush=True)
    except Exception as error:
        record['status'] = 'failed'
        record['error'] = str(error)
        print(f'  FAILED at {record.get("stage")}: {str(error).splitlines()[0]}', flush=True)
    record.update(completed_at=timestamp(), elapsed_seconds=time.perf_counter() - started)
    write_json(attempt / 'metrics.json', record)
    write_json(record_file, record)
    if record['status'] == 'completed':
        paper_status = run_paper_evaluation(job, seed, args, device, record)
        if paper_status == 'failed':
            return 'failed'
    return record['status']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(paper_evaluation=True)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--dataset', choices=['pinwheel', 'mnist', 'rnaseq', 'pendulum'])
    parser.add_argument('--models', nargs='+', help='Optional explicit subset of model names from the matrix')
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--pendulum-test-root', type=Path)
    parser.add_argument('--split', choices=['validation', 'test'], default='test')
    parser.add_argument('--eval-samples', type=int)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Resolve every configuration, dataset and training command without training')
    args = parser.parse_args(argv)
    if not (args.all or args.smoke or args.dataset):
        parser.error('Choose --all, --smoke or --dataset; full training is never launched implicitly')
    if args.all and (args.smoke or args.dataset or args.models or args.eval_samples or args.split != 'test'):
        parser.error('--all is the complete full matrix; use --dataset for a subset or evaluation overrides, and --smoke separately')
    if args.all and args.seeds and (len(args.seeds) != 3 or len(set(args.seeds)) != 3):
        parser.error('--all requires three distinct matched primary seeds')
    device = select_device(args.device)
    os.chdir(ROOT)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [job for job in experiment_matrix() if (not args.dataset or job['dataset'] == args.dataset)
            and (not args.models or job['model'] in args.models)]
    if not jobs:
        parser.error('No experiments match the requested dataset/models')
    plan = resolved_plan(jobs, args, device)
    print(save_plan(args.output, plan, args.smoke, device, partial=bool(args.dataset or args.models)), flush=True)
    if args.dry_run:
        print(f'DRY RUN: {len(plan)} seeded jobs resolved; no training or checkpoint loading performed.', flush=True)
        return 0
    counters = dict(completed=0, failed=0, skipped=0)
    invocation = []
    code_hash = source_hash()
    from make_report import make_report
    total = sum(len(job_seeds(job, args)) for job in jobs)
    try:
        for job in jobs:
            for seed in job_seeds(job, args):
                print(f'[{len(invocation) + 1}/{total}] {job["dataset"]}/{job["model"]}/{job.get("estimator", "-")} seed {seed}', flush=True)
                # Each process exits before the next independent experiment starts.
                status = run_job(job, seed, args, device, code_hash)
                counters[status] += 1
                invocation.append(dict(dataset=job['dataset'], model=job['model'], estimator=job.get('estimator'), seed=seed, status=status))
                write_json(args.output / 'last_invocation.json', dict(smoke=args.smoke, counts=counters, jobs=invocation, finished_at=timestamp()))
                if status != 'skipped' or len(invocation) == total:
                    make_report(args.output)
                print(f'Progress {len(invocation)}/{total}: {json.dumps(counters)}', flush=True)
    except KeyboardInterrupt:
        write_json(args.output / 'last_invocation.json', dict(smoke=args.smoke, counts=counters, jobs=invocation, interrupted=True, finished_at=timestamp()))
        make_report(args.output)
        print('Interrupted; saved jobs and completed training checkpoints will be reused on restart.', flush=True)
        return 130
    print(json.dumps(counters), flush=True)
    return 1 if counters['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
