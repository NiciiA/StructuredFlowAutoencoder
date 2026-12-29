"""Read dataset facts and write the resolved experiment plan; never train models."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def posterior_family(model, config):
    if model in ('lds_sfa', 'lds_sfa_sampled'):
        return 'gaussian_sample_history_fullcov' if config.get('flow', {}).get('sample_history') else 'gaussian_mean_history_fullcov'
    if model == 'sfa_deterministic':
        return 'deterministic'
    if model not in ('sfa', 'sfa_cnf'):
        return None
    fixed = config.get('flow', {}).get('fix_z')
    return 'gaussian' if fixed is True else 'cnf' if fixed is False else 'unknown'


def historical_pinwheel_cnf(dataset, model, config):
    return dataset == 'pinwheel' and (model == 'sfa_cnf'
        or (model == 'sfa' and posterior_family(model, config) == 'cnf'))


def read_run_record(path):
    """Label historical Pinwheel CNF records in memory; never edit their files."""
    record = json.loads(Path(path).read_text())
    record['posterior_family'] = posterior_family(record.get('model'), record.get('config', {}))
    if (record.get('dataset') == 'pinwheel' and record.get('model') == 'sfa'
            and record['posterior_family'] == 'cnf'):
        record['model'] = 'sfa_cnf'
    return record


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=64)
def dataset_details(data_json, smoke):
    data = json.loads(data_json)
    kind = data['dataset']
    facts = dict(blockers=[], sources={}, dimensions=None, train_samples=None, validation_samples=None, test_samples=None)
    try:
        if kind == 'PinWheel':
            facts.update(train_samples=data['n_classes'] * data['samplesize'],
                         validation_samples=data['n_classes'] * data['test_samplesize'],
                         test_samples=data['n_classes'] * data['test_samplesize'], dimensions=[2],
                         distribution=dict(radial_std=.15, tangential_std=.05, rate=.25, scale=10))
        elif kind == 'MNIST':
            from dataloader.dataloader_mnist import get_mnist, official_train_indices
            train, _, sampler, validation = get_mnist(10, 'data', data['samplesize'], data['test_samplesize'],
                download=False, train_validation_seed=data['train_validation_seed'], full_training_pool=not smoke)
            from torchvision.datasets import MNIST
            test = MNIST('data_test', train=False, download=False)
            if len(test) != 10000 or tuple(train.data.shape[1:]) != (28, 28):
                raise ValueError('Official MNIST requires 60,000 train / 10,000 test images at 28x28')
            a, b = official_train_indices(train, data['train_validation_seed'])
            assert len(a) == 54000 and len(b) == 6000 and not set(a) & set(b)
            for name, dataset in [('official_train', train), ('official_test', test)]:
                facts['sources'][name] = hashlib.sha256(dataset.data.numpy().tobytes() + dataset.targets.numpy().tobytes()).hexdigest()
            facts.update(train_samples=len(sampler), validation_samples=len(validation), test_samples=len(test),
                         dimensions=[1, 28, 28], official_training_pool=len(train), split_seed=data['train_validation_seed'])
        elif kind == 'RNA':
            import anndata as ad
            path = Path(data['root']) / 'kang_normalized_hvg.h5ad'
            facts['dimensions'] = [data['size']]
            if not path.is_file():
                raise FileNotFoundError(f'Complete processed Kang cohort unavailable: {path}; need 5,000 HVGs, cell_type, condition and split_B metadata')
            cohort = ad.read_h5ad(path, backed='r')
            try:
                required = [data['label_key'], data['split_key']] + ([] if smoke else ['condition'])
                if cohort.n_vars != data['size'] or (not smoke and cohort.n_vars != 5000):
                    raise ValueError(f'Full Kang needs 5,000 HVGs, found {cohort.n_vars}')
                if any(key not in cohort.obs or cohort.obs[key].isna().any() for key in required):
                    raise ValueError(f'Kang metadata missing/incomplete; required: {required}')
                if not smoke:
                    from dataloader.dataloader_baselines import validate_kang_cell_types
                    validate_kang_cell_types(cohort.obs, data['label_key'], data['split_key'],
                                             data['train_split'], data['val_split'])
                if not smoke and (cohort.obs['condition'].nunique() < 2 or '_smoke_fixtures' in path.resolve().parts):
                    raise ValueError('Full Kang requires real treated/control cohort metadata; smoke fixtures are not accepted')
                for split, value in [('train', data['train_split']), ('validation', data['val_split']), ('test', data['test_split'])]:
                    count = int((cohort.obs[data['split_key']] == value).sum())
                    if not count:
                        raise ValueError(f'Kang {split} membership is empty')
                    facts[split + '_samples'] = count
                if sum(facts[key + '_samples'] for key in ['train', 'validation', 'test']) != cohort.n_obs:
                    raise ValueError('Configured Kang splits must cover the entire supplied cohort')
                facts.update(cells=cohort.n_obs, genes=cohort.n_vars,
                             cell_type_counts={str(k): int(v) for k, v in cohort.obs[data['label_key']].value_counts().items()},
                             condition_counts={str(k): int(v) for k, v in cohort.obs['condition'].value_counts().items()} if 'condition' in cohort.obs else {},
                             preprocessing_verification='Source schema/counts verified; exact filtering/cohort provenance not independently available in the author release. No claim of exact reproduction.')
                facts['sources'][str(path.resolve())] = file_hash(path)
            finally:
                cohort.file.close()
        elif kind == 'PENDULUM':
            facts.update(dimensions=[data['S'], data['channel'], data['p'], data['p']],
                         source_sequence_length=data['Stotal'], model_window_length=data['S'], state_dimension=data['n'])
            from dataloader.dataloader_baselines import pendulum_datasets
            from utils import dict2namespace
            missing = [str(Path(data[key]) / 'pendulum.npz') for key in ['root', 'val_root', 'test_root']
                       if not data.get(key) or not (Path(data[key]) / 'pendulum.npz').is_file()]
            if missing:
                raise FileNotFoundError('Independent Pendulum trajectory caches missing: ' + ', '.join(missing))
            datasets = pendulum_datasets(dict2namespace(dict(data=data)))
            for split, count_key in [('train', 'samplesize'), ('validation', 'test_samplesize'), ('test', 'test_count')]:
                facts[split + '_samples'] = len(datasets[split])
                facts[split + '_trajectories'] = data[count_key]
            for key in ['root', 'val_root', 'test_root']:
                path = Path(data[key]) / 'pendulum.npz'
                facts['sources'][str(path.resolve())] = file_hash(path)
    except Exception as error:
        facts['blockers'].append(str(error))
    return facts


def training_schedule(job, config):
    training = config['training']
    stages = {'autoencoder': training['ae_epochs'], 'flow': training['flow_epochs']} if job['model'] in ('latentfm', 'latentfm_vae') else {job['model']: training['n_epochs']}
    smoke = config['experiment_protocol']['mode'] == 'smoke'
    native = job['model'] in ('sfa', 'sfa_cnf', 'sfa_deterministic', 'mixture_sfa', 'mixture_sfa_joint', 'lds_sfa', 'lds_sfa_sampled')
    return dict(epochs=stages, batch_size=training['batch_size'], max_steps=2 if smoke and native else -1,
                limit_train_batches=2 if smoke else 1., limit_val_batches=1 if smoke else 1., early_stopping=False,
                optimizer='AdamW', optim=config['optim'], checkpoint_selection='best validation loss, per stage',
                source=config['experiment_protocol']['budget_source'],
                lr_schedule=('Author warmup/cosine, manual epoch cadence corrected and explicitly recorded' if native else 'constant learning rate; local baseline design'),
                integration=(dict(observation=dict(method='dopri5', atol=1e-5, rtol=1e-5,
                                                    existing_fallback='midpoint'),
                                  posterior=dict(method='dopri5', atol=1e-8, rtol=1e-8)
                                  if config.get('flow', {}).get('fix_z') is False else None,
                                  mps_time_dtype='float32') if native else
                             dict(method='midpoint', steps=config['sample']['steps'])
                             if job['model'] in ('fm', 'latentfm', 'latentfm_vae') else None),
                implementation_notes=['Native MNIST vector-field hidden_dim is 784 (YAML hidden_dim=512 is not consumed by the released runner).',
                                      'Native continuous/mixture SCFM uses default sig_min=1e-4; YAML flow.sig_min is not consumed by the released setup.'] if native else [])


def save_plan(root, entries, smoke, device, partial=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    name = 'smoke_plan' if smoke else 'full_plan'
    plan_path = root / (name + '.json')
    if partial and plan_path.exists():
        def key(entry):
            job = entry['job']
            return job['dataset'], job['model'], job.get('estimator'), entry['seed']
        merged = {key(entry): entry for entry in json.loads(plan_path.read_text())['jobs']}
        merged.update({key(entry): entry for entry in entries})
        entries = list(merged.values())
    # Older saved plans may still contain the retired CNF experiment.
    entries = [entry for entry in entries if not historical_pinwheel_cnf(
        entry['job']['dataset'], entry['job']['model'], entry['config'])]
    (root / (name + '.json')).write_text(json.dumps(dict(mode='smoke' if smoke else 'full', device=str(device),
        training_started=False, jobs=entries), indent=2) + '\n')
    lines = ['# Resolved ' + name.replace('_', ' '), '', '**No training is started by dry-run.**', '',
             f'{len(entries)} seeded jobs; {sum(bool(e["data"]["blockers"]) for e in entries)} jobs have dataset blockers.', '',
             '| Dataset | Model / estimator / conditioning | Posterior | Seed | Epochs | Batch | Training samples | Dimensions | Source / dataset status |',
             '|---|---|---|---|---|---|---|---|---|']
    for entry in entries:
        job, config, data = entry['job'], entry['config'], entry['data']
        schedule = entry['schedule']
        samples = data['train_samples'] if data['train_samples'] is not None else 'unavailable; all source training members required'
        if job['dataset'] == 'pendulum':
            samples = f"{config['data']['samplesize']} trajectories / {config['data']['samplesize'] * ((config['data']['Stotal'] - config['data']['S']) // config['data']['stride'] + 1)} windows"
        mode = config.get('flow', {}).get('posterior_conditioning', '-') if 'mixture_sfa' in job['model'] else '-'
        lines.append('| ' + ' | '.join(map(str, [job['dataset'], f"{job['model']}/{job.get('estimator', '-')}/{mode}", posterior_family(job['model'], config) or '-', entry['seed'],
            schedule['epochs'], schedule['batch_size'], samples, data['dimensions'], schedule['source'] + '; ' + ('BLOCKED: ' + '; '.join(data['blockers']) if data['blockers'] else 'available')])) + ' |')
    lines += ['', 'Full effective architectures, optimizers, configurations and subprocess commands are in the adjacent JSON.', '',
              'Author n_iters fields do not control these Lightning loops; max_epochs is the active budget. Baseline schedules and widths are labeled adaptations.']
    (root / (name + '.md')).write_text('\n'.join(lines) + '\n')
    return '\n'.join(lines)
