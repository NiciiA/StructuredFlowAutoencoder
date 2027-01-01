"""Optional notebook experiments, using the existing runners and evaluators.

Importing, planning and checkpoint evaluations do not train generative models.
Run-all explicitly trains missing requested dimensions, then reuses the caches.
"""
import copy
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from contextlib import redirect_stdout, redirect_stderr
import warnings
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src_sfa'), str(ROOT / 'scripts')]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compat import select_device, floating_dtype, odeint
from compare import load_sfa
from evaluation_baselines import (evaluation_data, evaluate_baseline, evaluation_seed,
                                 save_samples, synchronize)
from experiment_audit import file_hash, read_run_record, historical_pinwheel_cnf
from result_statistics import seed_interval
from runner_baselines import BaselineLightningModule
from run_experiments import experiment_matrix, prepare_config, next_attempt, write_json
from utils import dict2namespace

DIMENSIONS = dict(pinwheel=[2, 4, 8], mnist=[8, 16, 32])
CLASSIFIER_MODELS = ['vae', 'vampvae', 'latentfm', 'sfa', 'mixture_sfa', 'mixture_sfa_joint']


def saved_path(path, results):
    path = Path(path)
    if path.exists():
        return path.resolve()
    # Checkpoints may have moved from a Mac checkout into Drive, or vice versa.
    if '/results/' in str(path):
        return Path(results).resolve() / str(path).split('/results/', 1)[1]
    return path


def records_from(results):
    results = Path(results).resolve()
    paths = list(results.glob('**/seed_*/metrics.json'))
    paths += list((results / 'additional_experiments/training').glob('**/fit.json'))
    records = []
    for path in paths:
        if 'additional_experiments' in path.parts and path.name != 'fit.json':
            continue
        record = read_run_record(path)
        if historical_pinwheel_cnf(record['dataset'], record['model'], record.get('config', {})):
            continue
        for name in ['checkpoint', 'attempt']:
            if record.get(name):
                record[name] = str(saved_path(record[name], results))
        record['record_path'] = str(path.resolve())
        records.append(record)
    return records


def available_records(results, smoke=False):
    available = []
    for record in records_from(results):
        if bool(record.get('smoke_test')) != smoke or not Path(record.get('checkpoint', '')).is_file():
            continue
        training = record.get('config', {}).get('training', {})
        expected = ({'autoencoder': training.get('ae_epochs'), 'flow': training.get('flow_epochs')}
                    if record['model'] in ('latentfm', 'latentfm_vae') else
                    {record['model']: training.get('n_epochs')})
        progress = record.get('training_progress', {})
        fit_finished = bool(progress) and all(
            epochs is not None and progress.get(stage, {}).get('epochs_completed') == epochs
            and progress[stage].get('stop_reason') == 'max_epochs' for stage, epochs in expected.items())
        # An evaluation failure does not invalidate completed training.
        if record.get('status') == 'completed' or fit_finished:
            available.append(record)
    return available


def scientific_config(config):
    config = copy.deepcopy(config)
    for key in ['device', 'budget_source', 'reproduction', 'experiment_protocol']:
        config.pop(key, None)
    for key in ['root', 'val_root', 'test_root']:
        config.get('data', {}).pop(key, None)
    return config


def latent_plan(results='results', seeds=(123,), smoke=False, dimensions=None):
    results = Path(results).resolve()
    existing = available_records(results, smoke)
    args = SimpleNamespace(output=results, smoke=smoke, split='test', eval_samples=None,
                           data_root=Path('data'), pendulum_test_root=None)
    rows = []
    for dataset, sizes in (dimensions or DIMENSIONS).items():
        job = next(j for j in experiment_matrix() if j['dataset'] == dataset and
                   j['model'] == 'sfa' and j.get('estimator') == 'single')
        for seed in seeds:
            base = prepare_config(job, seed, args)
            original_dim = base['flow']['z_dim']
            for dim in sizes:
                config = copy.deepcopy(base)
                config['flow']['z_dim'] = dim
                matches = [r for r in existing if r['dataset'] == dataset and r['model'] == 'sfa'
                           and r.get('estimator') == 'single' and r['seed'] == seed
                           and scientific_config(r['config']) == scientific_config(config)]
                record = max(matches, key=lambda r: r.get('completed_at', ''), default=None)
                rows.append(dict(dataset=dataset, dimension=dim, seed=seed, smoke=smoke,
                                 origin='primary matrix' if dim == original_dim else 'additional',
                                 status='checkpoint available' if record else 'missing checkpoint',
                                 checkpoint=record['checkpoint'] if record else None,
                                 record=record, config=config, job=job))
    return rows


def plan_table(plan):
    return pd.DataFrame([dict({k: r[k] for k in ['dataset', 'dimension', 'seed', 'origin', 'status', 'checkpoint']},
                              epochs=r['config']['training']['n_epochs'],
                              batch_size=r['config']['training']['batch_size'],
                              train_samples=(r['config']['data']['samplesize'] * r['config']['data']['n_classes']
                                             if r['dataset'] == 'pinwheel' else r['config']['data']['train_count']))
                         for r in plan])


def latent_training_folder(row, results):
    signature = hashlib.sha256(json.dumps(scientific_config(row['config']), sort_keys=True).encode()).hexdigest()[:12]
    return (Path(results).resolve() / 'additional_experiments/training' / row['dataset'] /
            f"z_{row['dimension']}" / f"seed_{row['seed']}" / signature)


def _fit_latent(row, results, device):
    """Existing model, loaders and Trainer; only the output and resume path differ."""
    import pytorch_lightning as pl
    from runner_continuous import LightningModule
    from runner_baselines import baseline_dataloaders
    from main import _get_runner_cls
    from evaluation_baselines import TrainingTimer
    from run_experiments import source_hash
    config = copy.deepcopy(row['config'])
    folder = latent_training_folder(row, results)
    folder.mkdir(parents=True, exist_ok=True)
    if row['dataset'] == 'pinwheel':
        config['data']['root'] = str(folder / 'data')
    summaries = sorted(folder.glob('attempt_*/exp/logs/*/comparison_summary.json'))
    summary = json.loads(summaries[-1].read_text()) if summaries else None
    progress = summary.get('progress', {}) if summary else {}
    complete = (summary and saved_path(summary.get('checkpoint', ''), results).is_file()
                and progress.get('epochs_completed') == config['training']['n_epochs']
                and progress.get('stop_reason') == 'max_epochs')
    if complete:
        attempt = summaries[-1].parents[3]
        summary['checkpoint'] = str(saved_path(summary['checkpoint'], results))
    else:
        checkpoints = sorted(folder.glob('attempt_*/exp/logs/*/last.ckpt'))
        resume = checkpoints[-1] if checkpoints else None
        attempt = resume.parents[3] if resume else next_attempt(folder)
        attempt.mkdir(exist_ok=True)
        (attempt / 'effective.yml').write_text(yaml.safe_dump(config, sort_keys=False))
        log_path = attempt / 'exp/logs' / row['job']['runner']
        args = SimpleNamespace(log_path=str(log_path), record_comparison=True, smoke_test=False)
        namespace = dict2namespace(copy.deepcopy(config))
        namespace.device = device
        if not hasattr(namespace.model, 'cnn'):
            namespace.model.cnn = namespace.data.dataset == 'MNIST'
        if row['dataset'] == 'pinwheel':
            Path(config['data']['root']).mkdir(parents=True, exist_ok=True)
            Path(config['data']['root'] + '_test').mkdir(parents=True, exist_ok=True)
        print('  ' + ('Resuming' if resume else 'Training') + f" {row['dataset']} z={row['dimension']} seed={row['seed']}", flush=True)
        previous_device = os.environ.get('SFA_DEVICE')
        try:
            os.environ['SFA_DEVICE'] = str(device)
            with (attempt / 'train.log').open('a') as log, redirect_stdout(log), redirect_stderr(log):
                pl.seed_everything(row['seed'], workers=True)
                runner = _get_runner_cls(row['job']['runner'])(args, namespace)
                train, validation = baseline_dataloaders(namespace, getattr(namespace.data, 'root', 'data'))
                namespace.data.train_count = len(train.dataset) if row['dataset'] == 'pinwheel' else len(train.sampler)
                model = LightningModule(runner.vt, runner.rt, runner.priorz, namespace, args)
                # Save optimizer/scheduler state at every completed epoch, on Drive.
                runner.trainer.checkpoint_callback.save_last = True
                if runner.trainer.progress_bar_callback:
                    runner.trainer.progress_bar_callback.disable()
                timer = TrainingTimer()
                runner.trainer.callbacks.append(timer)
                runner.trainer.fit(model, train, validation, ckpt_path=str(resume) if resume else None)
                progress = timer.progress
                # A disconnect can occur after the final checkpoint but before fit.json.
                if runner.trainer.current_epoch >= config['training']['n_epochs']:
                    progress.update(epochs_completed=config['training']['n_epochs'], stop_reason='max_epochs')
                summary = dict(checkpoint=runner.trainer.checkpoint_callback.best_model_path,
                               progress=progress, parameters=sum(p.numel() for p in model.parameters()),
                               training_seconds=None if resume else timer.seconds,
                               session_seconds=timer.seconds, resumed_from=str(resume) if resume else None)
                write_json(log_path / 'comparison_summary.json', summary)
        finally:
            if previous_device is None:
                os.environ.pop('SFA_DEVICE', None)
            else:
                os.environ['SFA_DEVICE'] = previous_device
    if progress.get('epochs_completed') != config['training']['n_epochs'] or progress.get('stop_reason') != 'max_epochs':
        raise RuntimeError('Incomplete dimension-training budget; checkpoints remain available for resume.')
    record = dict(dataset=row['dataset'], model='sfa', estimator='single', seed=row['seed'],
                  code_hash=source_hash(), config=config, device=str(device), smoke_test=False, status='completed',
                  checkpoint=summary['checkpoint'], attempt=str(attempt.resolve()), metrics={},
                  train_seconds=summary['training_seconds'], parameter_count=summary['parameters'],
                  training_progress={'sfa': progress}, resumed_from=summary.get('resumed_from'),
                  timing_scope='full fit' if summary['training_seconds'] is not None else 'cumulative fit time unavailable after disconnect')
    write_json(folder / 'fit.json', record)
    return record


def train_missing_latents(results='results', seeds=(123,), device='auto', confirm=False, include_primary=False, dimensions=None):
    if not confirm:
        raise ValueError('Long training is opt-in: pass confirm=True explicitly.')
    device = select_device(str(device))
    rows = []
    for row in latent_plan(results, seeds, dimensions=dimensions):
        item = {k: row[k] for k in ['dataset', 'dimension', 'seed']}
        if row['record'] is not None or (row['origin'] == 'primary matrix' and not include_primary):
            item.update(status='skipped', reason='checkpoint reused' if row['record'] else 'primary dimension not requested')
        else:
            try:
                folder = latent_training_folder(row, results)
                folder.mkdir(parents=True, exist_ok=True)
                request = folder / 'request.json'
                write_json(request, {key: value for key, value in row.items() if key != 'record'})
                # CUDA's existing DDP Trainer needs a script, not an interactive kernel.
                subprocess.run([sys.executable, str(Path(__file__).resolve()), '--fit-latent', str(request),
                                '--results', str(Path(results).resolve()), '--device', str(device)], check=True)
                record = json.loads((folder / 'fit.json').read_text())
                item.update(status='completed', checkpoint=record['checkpoint'])
            except Exception as error:
                item.update(status='failed', error=str(error))
                print('  Training failed:', row['dataset'], row['dimension'], str(error), flush=True)
        rows.append(item)
        output = Path(results).resolve() / 'additional_experiments'
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'training_progress.json', rows)
    return pd.DataFrame(rows)


def load_model(record, device='auto'):
    device = select_device(str(device))
    config = dict2namespace(copy.deepcopy(record['config']))
    config.device = device
    if record['model'] in ['sfa', 'sfa_deterministic', 'mixture_sfa', 'mixture_sfa_joint']:
        if not hasattr(config.model, 'cnn'):
            config.model.cnn = config.data.dataset == 'MNIST'
        runner = record['dataset'] + ('_mixture' if 'mixture' in record['model'] else '')
        # The existing runner's Trainer also reads SFA_DEVICE during setup.
        previous_device = os.environ.get('SFA_DEVICE')
        from main import _get_runner_cls
        import importlib
        runner_module = importlib.import_module(_get_runner_cls(runner).__module__)
        device_kwargs = runner_module.trainer_device_kwargs
        try:
            os.environ['SFA_DEVICE'] = str(device)
            if device.type == 'cuda':
                # This temporary Trainer only sets up frozen evaluation weights.
                # A single GPU avoids DDP's notebook restriction; training keeps DDP.
                runner_module.trainer_device_kwargs = lambda: dict(accelerator='gpu', devices=1, strategy='auto')
            model = load_sfa(record['checkpoint'], config, runner)
        finally:
            runner_module.trainer_device_kwargs = device_kwargs
            if previous_device is None:
                os.environ.pop('SFA_DEVICE', None)
            else:
                os.environ['SFA_DEVICE'] = previous_device
        model.module.requires_grad_(False)
    else:
        model = BaselineLightningModule.load_from_checkpoint(record['checkpoint'], map_location='cpu')
        model.to(device=device, dtype=floating_dtype(device)).eval().requires_grad_(False)
    return model


def cache_location(results, section, record, settings):
    device = torch.device(settings['device'])
    hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.platform()
    signature = dict(settings=settings, checkpoint_sha256=file_hash(record['checkpoint']),
                     config=record['config'], torch=torch.__version__, sklearn=sklearn.__version__,
                     hardware=hardware,
                     code=hashlib.sha256(Path(__file__).read_bytes() + b''.join((ROOT / name).read_bytes()
                         for name in ['src_sfa/evaluation_baselines.py', 'src_sfa/compare.py', 'src_sfa/compat.py',
                                      'src_sfa/sfa_llk.py', 'src_sfa/sfa_discrete.py', 'models/baselines.py',
                                      'dataloader/dataloader_mnist.py'])).hexdigest())
    key = hashlib.sha256(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()[:16]
    folder = Path(results).resolve() / 'additional_experiments' / section / key
    folder.mkdir(parents=True, exist_ok=True)
    return folder, signature


def evaluate_latents(results='results', seeds=(123,), device='auto', limit=None, smoke=False, dimensions=None):
    output = Path(results).resolve() / 'additional_experiments'
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in latent_plan(results, seeds, smoke, dimensions):
        if row['record'] is None:
            rows.append(dict(dataset=row['dataset'], dimension=row['dimension'], seed=row['seed'],
                             status='skipped', reason='missing checkpoint', metrics={}))
            continue
        try:
            record = row['record']
            count = limit or record['config']['evaluation']['n_samples']
            x, y = evaluation_data(dict2namespace(copy.deepcopy(record['config'])), 123, count)
            settings = dict(protocol='existing generic checkpoint evaluation', count=count,
                            device=str(select_device(str(device))), evaluation_seed=123, smoke=smoke,
                            observations_sha256=hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest())
            folder, signature = cache_location(results, 'latent_dimension', record, settings)
            path = folder / 'metrics.json'
            if path.exists() and json.loads(path.read_text()).get('status') == 'completed':
                rows.append(dict(json.loads(path.read_text()), cached=True))
                continue
            model = load_model(record, device)
            metrics, generated = evaluate_baseline(model, x, y, 123, len(x), model.config.evaluation.projections)
            save_samples(generated, model.config, folder / 'samples.png', reference=x)
            result = dict(dataset=row['dataset'], dimension=row['dimension'], seed=row['seed'],
                          status='completed', smoke_test=smoke, device=str(model.device), metrics=metrics,
                          checkpoint=record['checkpoint'], signature=signature,
                          protocol=f'generic, n={len(x)}, split={model.config.evaluation.split}',
                          exploratory=len(seeds) == 1 or smoke or (limit is not None and count < record['config']['evaluation']['n_samples']),
                          sample_plot=str(folder / 'samples.png'))
            write_json(path, result)
            rows.append(dict(result, cached=False))
        except Exception as error:
            rows.append(dict(dataset=row['dataset'], dimension=row['dimension'], seed=row['seed'],
                             status='failed', error=str(error), metrics={}))
            print('  Evaluation failed:', row['dataset'], row['dimension'], str(error), flush=True)
        pd.json_normalize(rows).to_csv(Path(results) / 'additional_experiments/latent_dimension.csv', index=False)
    plot_latent_metrics(rows, Path(results) / 'additional_experiments')
    return pd.json_normalize(rows) if rows else pd.DataFrame()


def plot_latent_metrics(rows, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    fields = dict(pinwheel=['w1_empirical', 'latent_nmi'],
                  mnist=['posterior_predictive_ssim', 'latent_nmi', 'latent_ari', 'generated_vendi'])
    for dataset, keys in fields.items():
        fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4), squeeze=False)
        for ax, field in zip(axes.flat, keys):
            selected = [r for r in rows if r['dataset'] == dataset and r['status'] == 'completed']
            groups = {}
            for r in selected:
                key = (r['dimension'], r['protocol'], r['device'], r['smoke_test'])
                groups.setdefault(key, []).append(r)
            for key, values in sorted(groups.items()):
                stats = seed_interval(values, field)
                if stats['n']:
                    ax.errorbar(key[0], stats['mean'], yerr=stats['ci_half_width'], marker='o', capsize=3)
                    ax.annotate(f"n={stats['n']}", (key[0], stats['mean']), xytext=(5, 5), textcoords='offset points')
            ax.set(xlabel='Latent dimension', ylabel=field, title=dataset)
            if not groups:
                ax.text(.5, .5, 'Awaiting compatible checkpoints', ha='center', transform=ax.transAxes)
        scope = 'SMOKE checkpoints — execution only; ' if any(r.get('smoke_test') for r in rows) else ''
        counts = sorted({r['metrics']['n_eval'] for r in rows if r['dataset'] == dataset and r['status'] == 'completed'})
        fig.suptitle(scope + f'Evaluation counts: {counts or "pending"}; exploratory at n=1\n95% Student t CI when n ≥ 2')
        fig.tight_layout(); fig.savefig(output / f'{dataset}_latent_dimension.png'); plt.close(fig)


def solver_sensitivity(record, results='results', device='auto', count=128, steps=(10, 25, 50, 100),
                       tolerances=(1e-3, 1e-5, 1e-7), seed=123):
    """Inference only: replace decode on this loaded instance and restore it."""
    if record['model'] != 'sfa' or record.get('estimator') != 'single' or not record['config']['flow']['fix_z']:
        raise ValueError('Use continuous Gaussian SFA single, not a posterior CNF or mixture.')
    device = select_device(str(device))
    x, y = evaluation_data(dict2namespace(copy.deepcopy(record['config'])), seed, count)
    model = None
    grid = [dict(method=method, steps=n) for method in ['euler', 'rk4'] for n in steps]
    grid += [dict(method='dopri5', rtol=tol, atol=tol) for tol in tolerances]
    rows = []
    for solver in grid:
        settings = dict(solver=solver, count=len(x), seed=seed, device=str(device),
                        observations_sha256=hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest())
        folder, signature = cache_location(results, 'ode_solver', record, settings)
        path = folder / 'metrics.json'
        if path.exists() and json.loads(path.read_text()).get('status') == 'completed':
            rows.append(dict(json.loads(path.read_text()), cached=True)); continue
        if model is None:
            model = load_model(record, device)
        vt = model.module.vt
        nfe, solves = [0], []
        def count_field(*args):
            nfe[0] += 1
        handle = vt.register_forward_hook(count_field)
        def decode(initial, z, t=None, s=None):
            options = dict(step_size=1. / solver['steps']) if 'steps' in solver else {}
            synchronize(model.device); began = time.perf_counter(); before = nfe[0]
            value = odeint(lambda time, state: vt(time, state, z=z, s=s), initial,
                          initial.new_tensor([1. if t is None else float(t), 0.]),
                          method=solver['method'], options=options,
                          rtol=solver.get('rtol', 1e-5), atol=solver.get('atol', 1e-5))[-1]
            synchronize(model.device)
            solves.append(dict(seconds=time.perf_counter() - began, nfe=nfe[0] - before))
            return value
        original = vt.decode
        row = dict(dataset=record['dataset'], model=record['model'], seed=record['seed'],
                   dimension=record['config']['flow']['z_dim'],
                   checkpoint=record['checkpoint'], solver=solver, signature=signature,
                   smoke_test=record.get('smoke_test', False), inference_only=True)
        try:
            vt.decode = decode
            # Warm up kernels without consuming the measurement's RNG stream.
            with evaluation_seed(seed), torch.no_grad():
                model.reconstruct(x.to(device=model.device, dtype=model.dtype))
            nfe[0] = 0; solves.clear()
            synchronize(model.device); started = time.perf_counter()
            metrics, generated = evaluate_baseline(model, x, y, seed, len(x), model.config.evaluation.projections)
            synchronize(model.device)
            row.update(status='completed', metrics=metrics, seconds=time.perf_counter() - started, nfe=nfe[0],
                       ode_seconds=sum(s['seconds'] for s in solves),
                       solves=[dict(role=role, **s) for role, s in zip(['reconstruction', 'generation', 'posterior prediction'], solves)],
                       timing_scope='complete fixed evaluator: encoding, generation, prediction and CPU metrics; warm-up excluded',
                       noise_protocol='same evaluation_seed, observation order and batch shape for every solver; deterministic fields consume no random draws')
            save_samples(generated, model.config, folder / 'samples.png', reference=x)
        except Exception as error:
            row.update(status='failed', error=str(error))
        finally:
            del vt.decode
            handle.remove()
            assert vt.decode == original
        write_json(path, row)
        rows.append(dict(row, cached=False))
    plot_solver_metrics(rows, Path(results) / 'additional_experiments')
    table = pd.json_normalize(rows)
    table.to_csv(Path(results) / 'additional_experiments' / f"{record['dataset']}_ode_solver.csv", index=False)
    return table


def plot_solver_metrics(rows, output):
    for dataset in sorted({r['dataset'] for r in rows}):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        fields = (['w1_empirical', 'posterior_predictive_mse'] if dataset == 'pinwheel' else
                  ['generated_vendi', 'posterior_predictive_ssim'])
        for pair, quality in zip(axes, fields):
            for method in ['euler', 'rk4', 'dopri5']:
                selected = [r for r in rows if r['dataset'] == dataset and r['status'] == 'completed'
                            and r['solver']['method'] == method and r['metrics'].get(quality) is not None]
                pair[0].plot([r['ode_seconds'] for r in selected], [r['metrics'][quality] for r in selected],
                             'o-', label=method)
                fixed = [r for r in selected if 'steps' in r['solver']]
                if fixed:
                    pair[1].plot([r['solver']['steps'] for r in fixed], [r['metrics'][quality] for r in fixed],
                                 'o-', label=method)
                for r in selected:
                    if method == 'dopri5':
                        pair[0].annotate(str(r['solver']['rtol']), (r['ode_seconds'], r['metrics'][quality]), fontsize=7)
            pair[0].set(xlabel='ODE solve seconds (CPU metrics excluded)', ylabel=quality)
            pair[1].set(xlabel='Fixed solver steps', ylabel=quality)
            pair[0].legend(fontsize=7); pair[1].legend(fontsize=7)
        scope = ' — SMOKE checkpoints, execution only' if any(r.get('smoke_test') for r in rows) else ''
        dimensions = sorted({r['dimension'] for r in rows if r['dataset'] == dataset})
        fig.suptitle(dataset + f' — z={dimensions}; inference-time ODE sensitivity; weights frozen' + scope)
        fig.tight_layout(); fig.savefig(Path(output) / f'{dataset}_solver_sensitivity.png'); plt.close(fig)


def posterior_mean_features(model, x):
    """Deterministic means; mixture means are concatenated with class probabilities."""
    if not hasattr(model, 'module'):
        features = model.encode(x)
        probabilities = model.class_probabilities(x)
        return torch.cat([features, probabilities], -1) if probabilities is not None else features
    flat = x.flatten(1)
    if not model.mixture:
        if not model.config.flow.fix_z:
            raise ValueError('This probe expects a Gaussian posterior mean, not a sampled CNF code.')
        return model.module.rt(flat).mean
    logits, _ = model.module.Rt.rsample(flat, flat.new_zeros(()))
    probabilities = logits.softmax(-1)
    if getattr(model.config.flow, 'posterior_conditioning', 'logits') == 'categorical':
        eye = torch.eye(logits.shape[1], device=x.device, dtype=x.dtype)
        means = torch.stack([model.module.rt(eye[k].expand(len(x), -1), flat, flat.new_zeros(())).mean
                             for k in range(len(eye))], 1)
        features = (means * probabilities[..., None]).sum(1)
    else:
        features = model.module.rt(logits, flat, flat.new_zeros(())).mean
    return torch.cat([features, probabilities], -1)


def mnist_linear_classifier(record, results='results', device='auto', n_train=54000, n_test=10000, seed=123):
    if record['dataset'] != 'mnist':
        raise ValueError('The linear probe uses MNIST only.')
    if record['config']['data'].get('train_validation_seed') != 123:
        raise ValueError('Checkpoint lacks the common 54,000/6,000 training split; do not risk test leakage.')
    if not record['config']['data'].get('logit_transform'):
        raise ValueError('This shared MNIST probe expects the existing logit preprocessing.')
    from torchvision.datasets import MNIST
    from dataloader.dataloader_mnist import official_train_indices, transform
    from torch.utils.data import DataLoader, Subset
    train = MNIST('data', train=True, download=False, transform=transform)
    test = MNIST('data_test', train=False, download=False, transform=transform)
    train_ids, _ = official_train_indices(train, 123)
    def subset(ids, labels, count):
        ids = np.asarray(ids)
        if count is None or count >= len(ids): return ids
        rng = np.random.default_rng(seed)
        return np.concatenate([rng.permutation(ids[np.asarray(labels)[ids] == k])[:count // 10 + (k < count % 10)]
                               for k in range(10)])
    train_ids = subset(train_ids, train.targets, n_train)
    test_ids = subset(np.arange(len(test)), test.targets, n_test)
    data_hash = hashlib.sha256(train.data.numpy().tobytes() + train.targets.numpy().tobytes() +
                               test.data.numpy().tobytes() + test.targets.numpy().tobytes()).hexdigest()
    settings = dict(protocol='frozen posterior means; mixtures add probabilities; StandardScaler + LogisticRegression(C=1)',
                    train_ids_sha256=hashlib.sha256(train_ids.tobytes()).hexdigest(),
                    test_ids_sha256=hashlib.sha256(test_ids.tobytes()).hexdigest(), data_sha256=data_hash,
                    seed=seed, device=str(select_device(str(device))), max_iter=1000)
    folder, signature = cache_location(results, 'linear_classifier', record, settings)
    path = folder / 'metrics.json'
    if path.exists() and json.loads(path.read_text()).get('status') == 'completed':
        return dict(json.loads(path.read_text()), cached=True)
    feature_path = folder / 'features.npz'
    if feature_path.exists():
        with np.load(feature_path) as data:
            a, b, ya, yb = [data[k] for k in ['train', 'test', 'train_labels', 'test_labels']]
    else:
        model = load_model(record, device)
        def extract(dataset, ids):
            features, labels = [], []
            with evaluation_seed(seed), torch.no_grad():
                for x, y in DataLoader(Subset(dataset, ids.tolist()), batch_size=128, shuffle=False):
                    z = posterior_mean_features(model, x.to(device=model.device, dtype=model.dtype))
                    if not torch.isfinite(z).all(): raise ValueError('Non-finite classifier features')
                    features.append(z.cpu().numpy()); labels.append(y.numpy())
            return np.concatenate(features), np.concatenate(labels)
        a, ya = extract(train, train_ids)
        b, yb = extract(test, test_ids)
        np.savez_compressed(feature_path, train=a, test=b, train_labels=ya, test_labels=yb)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000, random_state=seed))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        classifier.fit(a, ya)
    predicted = classifier.predict(b)
    matrix = confusion_matrix(yb, predicted, labels=range(10))
    np.save(folder / 'confusion_matrix.npy', matrix)
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay(matrix, display_labels=range(10)).plot(ax=ax, colorbar=False)
    ax.set_title(record['model'] + '/' + str(record.get('estimator') or '-') + ' — frozen linear probe')
    fig.tight_layout(); fig.savefig(folder / 'confusion_matrix.png'); plt.close(fig)
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
    assignments = KMeans(n_clusters=10, random_state=seed, n_init=10).fit_predict(b)
    feature_definition = 'posterior mean / deterministic encoder code'
    if record['model'] == 'mixture_sfa':
        feature_definition = 'Gaussian mean conditioned on deterministic logits + softmax class probabilities (legacy)'
    elif record['model'] in ('mixture_sfa_joint', 'mixture_svae'):
        feature_definition = 'class-probability-weighted continuous posterior mean + class probabilities'
    result = dict(status='completed', model=record['model'], estimator=record.get('estimator'), seed=record['seed'],
                  smoke_test=record.get('smoke_test', False), n_train=len(a), n_test=len(b), features=a.shape[1],
                  accuracy=float(accuracy_score(yb, predicted)), macro_f1=float(f1_score(yb, predicted, average='macro')),
                  latent_nmi=float(normalized_mutual_info_score(yb, assignments)), latent_ari=float(adjusted_rand_score(yb, assignments)),
                  feature_definition=feature_definition,
                  scaler_fit='training features only; held-out official test images never used in fit',
                  warnings=[str(w.message) for w in caught], signature=signature,
                  confusion_matrix=str(folder / 'confusion_matrix.png'))
    write_json(path, result)
    return dict(result, cached=False)


def plot_classifier_results(rows, results='results'):
    output = Path(results).resolve() / 'additional_experiments'
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    names = [r['model'] + '/' + str(r.get('estimator') or '-') for r in rows]
    axes[0].bar(range(len(rows)), [r['accuracy'] for r in rows])
    axes[0].set_xticks(range(len(rows)), names, rotation=55, ha='right', fontsize=7)
    axes[0].set_ylabel('Held-out linear accuracy')
    for r, name in zip(rows, names):
        axes[1].scatter(r['latent_nmi'], r['accuracy'], label=name)
        axes[2].scatter(r['latent_ari'], r['accuracy'])
    axes[1].set(xlabel='NMI of the same raw frozen features', ylabel='Linear accuracy')
    axes[2].set(xlabel='ARI of the same raw frozen features', ylabel='Linear accuracy')
    if rows: axes[1].legend(fontsize=6)
    if not rows:
        for ax in axes:
            ax.text(.5, .5, 'Awaiting full MNIST checkpoints', ha='center', transform=ax.transAxes)
    scope = ' — SMOKE checkpoints, execution only' if any(r.get('smoke_test') for r in rows) else ' — exploratory single-seed probes'
    fig.suptitle('Frozen MNIST representations; classifier training only' + scope)
    fig.tight_layout(); fig.savefig(output / 'mnist_linear_classifier.png'); plt.close(fig)


def write_confidence_intervals(results='results'):
    """Read original measurements; write only the additional CI tables."""
    from make_report import group_key, label
    output = Path(results).resolve() / 'additional_experiments'
    output.mkdir(parents=True, exist_ok=True)
    records = [r for r in records_from(results) if not r.get('smoke_test') and r.get('status') == 'completed']
    groups = {}
    for r in records: groups.setdefault(group_key(r), []).append(r)
    rows = []
    for group, values in groups.items():
        fields = sorted({k for r in values for k, v in r.get('metrics', {}).items()
                         if isinstance(v, (int, float)) and not isinstance(v, bool)
                         and not any(word in k for word in ['count', 'repeats', 'batch_size', 'projections'])})
        fields += ['train_seconds']
        for field in fields:
            rows.append(dict(group=label(group), metric=field, **seed_interval(values, field)))
    table = pd.DataFrame(rows)
    table.to_csv(output / 'confidence_intervals.csv', index=False)
    lines = ['# Across-seed confidence intervals', '',
             'Mean and sample SD are retained. The 95% interval is mean ± t(0.975,n−1) × SD/√n. '
             'Training seeds are the independent units; repeated evaluations are not seeds. '
             'No interval is reported at n=1. Intervals from three seeds can be very wide.', '',
             '| Group | Metric | n | Mean | SD | 95% CI |', '|---|---|---|---|---|---|']
    for row in rows:
        interval = f"[{row['ci_low']:.4g}, {row['ci_high']:.4g}]" if row['ci_low'] is not None else 'N/A (one seed)'
        lines.append(f"| {row['group']} | {row['metric']} | {row['n']} | {row['mean']} | {row['sd']} | {interval} |")
    (output / 'confidence_intervals.md').write_text('\n'.join(lines) + '\n')
    return table


def write_reproduction_analysis(results='results'):
    from paper_report import write_paper_comparison
    output = Path(results).resolve() / 'additional_experiments'
    output.mkdir(parents=True, exist_ok=True)
    records = [r for r in records_from(results) if not r.get('smoke_test') and r.get('status') == 'completed']
    write_paper_comparison(output, source_root=Path(results))
    from reproduction_notes import reproduction_notes
    (output / 'reproduction_differences.md').write_text(reproduction_notes(records) + '\n')
    from make_report import metric_figures, comparison_figures
    metric_figures(records, output)
    comparison_figures(records, output)
    return pd.DataFrame([dict(path=str(p)) for p in sorted(output.glob('*.md'))])


def write_reports(results='results'):
    table = write_confidence_intervals(results)
    write_reproduction_analysis(results)
    return table


def stage_table(rows, results, name):
    """Show cache hits as skipped; leave their saved measurements unchanged."""
    table = rows.copy() if isinstance(rows, pd.DataFrame) else pd.json_normalize(rows)
    if 'cached' in table:
        cached = table['cached'].eq(True)
        table.loc[cached, 'status'] = 'skipped'
        table.loc[cached, 'reason'] = 'matching evaluation reused'
    output = Path(results).resolve() / 'additional_experiments'
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / (name + '.csv'), index=False)
    return table


def run_latent_dimension_experiments(results='results', seeds=(123,), device='auto', limit=None,
                                     train_missing=True, smoke=False, dimensions=None):
    if smoke and train_missing:
        raise ValueError('Smoke checkpoints are evaluation-only here; missing training uses the full budgets.')
    output = Path(results).resolve() / 'additional_experiments'
    output.mkdir(parents=True, exist_ok=True)
    plan_table(latent_plan(results, seeds, smoke, dimensions)).to_csv(output / 'latent_plan.csv', index=False)
    training = (train_missing_latents(results, seeds, device, confirm=True, include_primary=True, dimensions=dimensions)
                if train_missing else pd.DataFrame())
    table = evaluate_latents(results, seeds, device, limit, smoke, dimensions)
    if not training.empty:
        for row in training.to_dict('records'):
            if row['status'] == 'failed':
                selected = ((table.dataset == row['dataset']) & (table.dimension == row['dimension']) &
                            (table.seed == row['seed']))
                table.loc[selected, 'status'] = 'failed'
                table.loc[selected, 'error'] = row['error']
    return stage_table(table, results, 'latent_dimension')


def run_ode_solver_experiments(results='results', device='auto', count=128, smoke=False):
    rows = []
    records = available_records(results, smoke)
    for dataset, original_dim in [('pinwheel', 1), ('mnist', 32)]:
        choices = [r for r in records if r['dataset'] == dataset and r['model'] == 'sfa'
                   and r.get('estimator') == 'single' and r['seed'] == 123 and r['config']['flow']['fix_z']]
        # Prefer the original dimension; otherwise reuse a completed sensitivity fit.
        choices.sort(key=lambda r: (r['config']['flow']['z_dim'] != original_dim, r['config']['flow']['z_dim']))
        if not choices:
            rows.append(dict(dataset=dataset, status='skipped', reason='missing Gaussian single checkpoint'))
        else:
            record = choices[0]
            print(f"  {dataset}: frozen SFA single, z={record['config']['flow']['z_dim']}", flush=True)
            try:
                table = solver_sensitivity(record, results, device, count)
                table['dimension'] = record['config']['flow']['z_dim']
                rows.extend(table.to_dict('records'))
            except Exception as error:
                rows.append(dict(dataset=dataset, status='failed', error=str(error)))
                print('  ODE evaluation failed:', dataset, str(error), flush=True)
        stage_table(rows, results, 'ode_solver')
    return stage_table(rows, results, 'ode_solver')


def run_mnist_classifier_experiments(results='results', device='auto', n_train=2000, n_test=1000, smoke=False):
    records = available_records(results, smoke)
    targets = [('vae', None), ('vampvae', None), ('latentfm', None)]
    targets += [('sfa', estimator) for estimator in ['single', 'mean4', 'cross']]
    targets += [('mixture_sfa', 'single'), ('mixture_sfa_joint', 'single')]
    rows = []
    for model, estimator in targets:
        matches = [r for r in records if r['dataset'] == 'mnist' and r['model'] == model
                   and r.get('estimator') == estimator and r['seed'] == 123
                   and (model != 'sfa' or r['config']['flow']['z_dim'] == 32)]
        if not matches:
            rows.append(dict(model=model, estimator=estimator, status='skipped', reason='missing checkpoint'))
        else:
            record = max(matches, key=lambda r: r.get('completed_at', ''))
            print(f"  MNIST probe: {model}/{estimator or '-'}", flush=True)
            try:
                rows.append(mnist_linear_classifier(record, results, device, n_train, n_test))
            except Exception as error:
                rows.append(dict(model=model, estimator=estimator, status='failed', error=str(error)))
                print('  Classifier failed:', model, str(error), flush=True)
        stage_table(rows, results, 'mnist_linear_classifier')
    plot_classifier_results([r for r in rows if r['status'] == 'completed'], results)
    return stage_table(rows, results, 'mnist_linear_classifier')


def run_all_additional_experiments(results='results', seeds=(123,), device='auto', limit=128,
                                   n_train=2000, n_test=1000, train_missing=True, smoke=False, dimensions=None):
    """Five ordinary calls, saving progress after each one. No original matrix run."""
    output = Path(results).resolve() / 'additional_experiments'
    output.mkdir(parents=True, exist_ok=True)
    runs = output / 'runs'
    runs.mkdir(exist_ok=True)
    run = next_attempt(runs)
    run.mkdir()
    stages = [
        ('Latent dimension sensitivity', lambda: run_latent_dimension_experiments(
            results, seeds, device, limit, train_missing, smoke, dimensions)),
        ('ODE solver sensitivity', lambda: run_ode_solver_experiments(results, device, limit or 128, smoke)),
        ('MNIST linear classifier', lambda: run_mnist_classifier_experiments(results, device, n_train, n_test, smoke)),
        ('Confidence intervals', lambda: write_confidence_intervals(results)),
        ('Reproduction differences and final plots', lambda: write_reproduction_analysis(results)),
    ]
    summary = []
    write_json(run / 'summary.json', summary)
    for index, (name, function) in enumerate(stages, 1):
        print(f'[{index}/5] {name}', flush=True)
        started = time.perf_counter()
        item = dict(experiment=name, status='running', completed=0, skipped=0, failed=0)
        summary.append(item)
        write_json(run / 'summary.json', summary)
        try:
            table = function()
            table.to_csv(run / f'{index}.csv', index=False)
            if 'status' in table:
                counts = table.status.value_counts()
                item.update({key: int(counts.get(key, 0)) for key in ['completed', 'skipped', 'failed']})
            else:
                item['completed' if len(table) else 'skipped'] = 1
            item['status'] = 'failed' if item['failed'] else 'completed' if item['completed'] else 'skipped'
        except Exception as error:
            item.update(status='failed', failed=1, error=str(error))
            print('  Failed:', str(error), '— continuing.', flush=True)
        item['seconds'] = time.perf_counter() - started
        write_json(run / 'summary.json', summary)
        pd.DataFrame(summary).to_csv(run / 'summary.csv', index=False)
        print(f"  {item['status']}: {item['completed']} completed, {item['skipped']} skipped, {item['failed']} failed", flush=True)
    table = pd.DataFrame(summary)
    print('\n' + table[['experiment', 'status', 'completed', 'skipped', 'failed']].to_string(index=False), flush=True)
    print('Saved progress:', run, flush=True)
    return table


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Train one requested additional latent dimension with the existing SFA runner.')
    parser.add_argument('--fit-latent', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    _fit_latent(json.loads(args.fit_latent.read_text()), args.results, select_device(args.device))
