"""Regenerate Markdown, booktabs LaTeX and CSV solely from saved measured results."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
from experiment_audit import posterior_family, read_run_record, historical_pinwheel_cnf
from result_statistics import seed_interval


TABLES = [
    ('Pinwheel', lambda r: r['dataset'] == 'pinwheel',
     [('W1 ↓', 'w1_empirical'), ('Latent NMI ↑', 'latent_nmi'), ('Class NMI ↑', 'mixture_nmi'), ('Shuffle MSE gap', 'shuffle_mse_gap')]),
    ('MNIST continuous latents', lambda r: r['dataset'] == 'mnist' and not r['model'].startswith('mixture'),
     [('Reconstruction SSIM ↑', 'reconstruction_ssim'), ('Predictive SSIM ↑', 'posterior_predictive_ssim'), ('Latent NMI ↑', 'latent_nmi'), ('Latent ARI ↑', 'latent_ari')]),
    ('MNIST mixture latents', lambda r: r['dataset'] == 'mnist' and r['model'].startswith('mixture'),
     [('Predictive SSIM ↑', 'posterior_predictive_ssim'), ('Class NMI ↑', 'mixture_nmi'), ('Class ARI ↑', 'mixture_ari'), ('softNMI (repo) ↑', 'mixture_soft_nmi_repository')]),
    ('RNA-seq', lambda r: r['dataset'] == 'rnaseq',
     [('Generated Vendi ↑', 'generated_vendi'), ('Latent NMI ↑', 'latent_nmi'), ('Latent ARI ↑', 'latent_ari'), ('Sliced W1 ↓', 'sliced_wasserstein')]),
    ('Pendulum', lambda r: r['dataset'] == 'pendulum',
     [('Predictive pixel RMSE ↓', 'posterior_predictive_rmse'), ('Raw latent RMSE ↓', 'rmse_z_raw'), ('Frame-delta W1 ↓', 'frame_delta_wasserstein'), ('Acceleration W1 ↓', 'acceleration_wasserstein')]),
    ('SFA estimator ablations', lambda r: r['model'] in ('sfa', 'mixture_sfa_joint') and r['dataset'] in ('pinwheel', 'mnist'),
     [('Gradient variance ↓', 'gradient_variance'), ('Latent-use MSE', 'latent_use_effect_mse'), ('Shuffle MSE gap', 'shuffle_mse_gap'), ('Training seconds ↓', 'train_seconds')]),
    ('Sample quality and diversity', lambda r: r['dataset'] != 'pendulum',
     [('Generated Vendi ↑', 'generated_vendi'), ('Reference Vendi', 'reference_vendi'), ('Sliced W1 ↓', 'sliced_wasserstein')]),
    ('Runtime and parameter counts', lambda r: True,
     [('Training seconds ↓', 'train_seconds'), ('Elapsed seconds ↓', 'elapsed_seconds'), ('Parameters', 'parameter_count'),
      ('CUDA peak bytes', 'peak_device_memory_bytes'), ('MPS bytes after fit', 'mps_allocated_after_bytes')]),
]


def metric(record, key):
    value = record.get(key, record.get('metrics', {}).get(key))
    if key in ('epochs_completed', 'optimizer_steps_completed'):
        measured = [phase.get(key) for phase in record.get('training_progress', {}).values()]
        value = sum(measured) if measured and all(v is not None for v in measured) else None
    if key in ('peak_device_memory_bytes', 'mps_allocated_after_bytes'):
        memory = record.get('memory') or {}
        phases = [memory] if key in memory else [value for value in memory.values() if isinstance(value, dict)]
        values = [phase[key] for phase in phases if phase.get(key) is not None]
        value = max(values) if values else None
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def group_key(record):
    config = json.loads(json.dumps(record.get('config', {})))
    config.pop('seed', None)
    for key in ('root', 'val_root', 'test_root'):
        config.get('data', {}).pop(key, None)
    protocol = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    training_code = record.get('training_code_hash') or record.get('code_hash') or 'legacy-unknown-source'
    protocol = hashlib.sha256((protocol + training_code).encode()).hexdigest()[:8]
    return (record['dataset'], record['model'], record.get('estimator') or '-', record['device'],
            record.get('smoke_test', False), record.get('evaluation', {}).get('evaluation_split', '?'), protocol,
            posterior_family(record['model'], record.get('config', {})) or '-')


def label(key):
    dataset, model, estimator, device, smoke, split, protocol, posterior = key
    family = f' [{posterior} posterior]' if posterior != '-' else ''
    return f'{dataset}/{model}' + (f' ({estimator})' if estimator != '-' else '') + family + f' [{device}, {split}, {protocol}]'


def format_values(values, latex=False):
    values = [value for value in values if value is not None]
    if not values:
        return '--'
    if len(values) == 1:
        return f'{values[0]:.4g}'
    separator = r' $\pm$ ' if latex else ' ± '
    return f'{mean(values):.4g}' + separator + f'{stdev(values):.3g}'


def tex_escape(text):
    text = str(text).replace('\\', r'\textbackslash{}')
    for old, new in [('&', r'\&'), ('%', r'\%'), ('_', r'\_'), ('#', r'\#')]:
        text = text.replace(old, new)
    return text.replace('↑', r'$\uparrow$').replace('↓', r'$\downarrow$')


def make_report(root=Path('results')):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    paths = sorted(path for path in root.rglob('metrics.json') if path.parent.name.startswith('seed_'))
    records_by_identity = {}
    for path in paths:
        record = read_run_record(path)
        identity = (record['dataset'], record['model'], record.get('estimator'), record['seed'],
                    record['device'], record.get('smoke_test'), json.dumps(record.get('config', {}), sort_keys=True))
        # New sfa_cnf paths sort after legacy sfa paths. Count a retried identity once.
        records_by_identity[identity] = record
    records = list(records_by_identity.values())
    archived_cnf = [r for r in records if historical_pinwheel_cnf(r['dataset'], r['model'], r.get('config', {}))]
    records = [r for r in records if not historical_pinwheel_cnf(r['dataset'], r['model'], r.get('config', {}))]
    completed = [record for record in records if record.get('status') == 'completed']
    incomplete = [record for record in records if record.get('status') != 'completed']
    current_attempts = {str(Path(r['attempt']).resolve()) for r in records if r.get('attempt')}
    historical_failures = []
    for path in root.glob('**/attempt_*/metrics.json'):
        if 'paper_v1' in path.parts:
            continue
        if str(path.parent.resolve()) not in current_attempts:
            record = read_run_record(path)
            if record.get('status') == 'failed' and not historical_pinwheel_cnf(record['dataset'], record['model'], record.get('config', {})):
                historical_failures.append(record)
    markdown = ['# SFA project experiment report', '',
                'Generated exclusively from saved run records. **Smoke runs are execution checks, not reproduction evidence.**', '',
                f'Attempted run identities: {len(records)}; completed: {len(completed)}; failed/incomplete: {len(incomplete)}.', '',
                'Each one-seed cell is a measured value. With two or more completed seeds, cells show the mean ± sample standard deviation; no confidence interval is inferred.', '',
                'Reconstruction, posterior predictive draws and unconditional generation are distinct. Raw training losses across model families are not ranked.', '']
    markdown += ['Cells marked reconstruction retain the native adapter behavior; SFA uses a posterior predictive draw. The predictive columns give the explicitly sampled comparison across applicable models.', '',
                 'Only matching posterior families, configurations, devices, splits and modes are aggregated. The short protocol hash in each row distinguishes changed settings.', '',
                 'Pinwheel sfa uses the paper-described Gaussian posterior. Historical CNF runs are excluded from the active matrix, totals, comparison tables and plots; their files remain unchanged.', '']
    planned_latex = []
    for mode in ['full', 'smoke']:
        plan_file = root / (mode + '_plan.json')
        if not plan_file.exists():
            continue
        plan = json.loads(plan_file.read_text())
        markdown += ['## Requested ' + mode + ' matrix and training budgets', '',
                     '| Dataset / model / estimator | Posterior | Seed | Required epochs | Batch | Dataset counts / dimensions | Actual epochs / optimizer steps | Status / blocker |',
                     '|---|---|---|---|---|---|---|---|']
        status_groups = {}
        for entry in plan['jobs']:
            if historical_pinwheel_cnf(entry['job']['dataset'], entry['job']['model'], entry['config']):
                continue
            job = dict(entry['job'])
            family = posterior_family(job['model'], entry['config'])
            if job['dataset'] == 'pinwheel' and job['model'] == 'sfa' and family == 'cnf':
                job['model'] = 'sfa_cnf'
            matches = [r for r in records if r['dataset'] == job['dataset'] and r['model'] == job['model']
                       and r.get('estimator') == job.get('estimator') and r['seed'] == entry['seed'] and r.get('smoke_test') == (mode == 'smoke')
                       and (not entry.get('device') or entry['device'] == r.get('device'))
                       and r.get('config') == entry['config']]
            record = matches[-1] if matches else None
            data = entry['data']
            status = record['status'] if record else ('blocked, not attempted' if data['blockers'] else 'pending, not attempted')
            status_groups.setdefault((job['dataset'], job['model'], job.get('estimator') or '-'), []).append((entry, status.split(',')[0]))
            error = record.get('error', '') if record else '; '.join(data['blockers'])
            if error:
                status += ': ' + error.splitlines()[0].replace('|', '/')
            counts = '/'.join(str(data.get(k + '_samples', '?')) for k in ['train', 'validation', 'test'])
            actual = str(metric(record, 'epochs_completed')) + ' / ' + str(metric(record, 'optimizer_steps_completed')) if record else '--'
            markdown.append('| ' + ' | '.join(map(str, [f"{job['dataset']}/{job['model']}/{job.get('estimator', '-')}", family or '-', entry['seed'],
                entry['schedule']['epochs'], entry['schedule']['batch_size'], counts + '; ' + str(data['dimensions']), actual, status])) + ' |')
        markdown += ['', 'Full configuration, source and subprocess details: [' + mode + '_plan.json](' + mode + '_plan.json). Counts are train/validation/test; unknown source counts are never inferred from toy fixtures.', '']
        for dataset in sorted({key[0] for key in status_groups}):
            planned_latex += [r'\begin{table}[htbp]', r'\centering', r'\caption{' + tex_escape(mode + ' planned budgets and execution status: ' + dataset) + '}',
                r'\label{tab:plan-' + mode + '-' + dataset + '}', r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{llll}',
                r'\toprule', r'Model / estimator & Required seeds & Required epochs & Execution status \\', r'\midrule']
            for key, values in status_groups.items():
                if key[0] != dataset:
                    continue
                seeds = ', '.join(str(entry['seed']) for entry, _ in values)
                counts = {status: sum(s == status for _, s in values) for _, status in values}
                status = ', '.join(f'{name}: {count}' for name, count in counts.items())
                epochs = ', '.join(f'{name}: {number}' for name, number in values[0][0]['schedule']['epochs'].items())
                family = posterior_family(values[0][0]['job']['model'], values[0][0]['config'])
                name = key[1] + '/' + key[2] + (f' ({family} posterior)' if family else '')
                planned_latex.append(' & '.join(tex_escape(value) for value in [name, seeds, epochs, status]) + r' \\')
            planned_latex += [r'\bottomrule', r'\end{tabular}}', r'\end{table}', '']
    latex = ['% Requires \\usepackage{booktabs,graphicx}; budgets/statuses from plans; metrics from completed runs only.',
             '% One seed: measured value. Multiple seeds: mean +/- sample standard deviation.'] + planned_latex
    groups = {}
    for record in completed:
        groups.setdefault(group_key(record), []).append(record)
    for smoke in [True, False]:
        selected = {key: values for key, values in groups.items() if key[4] == smoke}
        if not selected:
            continue
        mode = 'SMOKE TESTS — no scientific conclusions' if smoke else 'Full configured experiments'
        markdown += ['## ' + mode, '']
        for title, predicate, columns in TABLES:
            rows = [(key, values) for key, values in selected.items() if predicate(values[0])]
            markdown += ['### ' + title, '']
            if not rows:
                markdown += ['No completed measurements available.', '']
                continue
            heads = ['Model / device / split', 'Seeds'] + [name for name, _ in columns]
            markdown += ['| ' + ' | '.join(heads) + ' |', '| ' + ' | '.join(['---'] * len(heads)) + ' |']
            caption = title + (' (smoke tests only)' if smoke else ' (measured held-out results)')
            latex += [r'\begin{table}[htbp]', r'\centering', r'\caption{' + tex_escape(caption) + '}',
                      r'\label{tab:' + title.lower().replace(' ', '-').replace('/', '-') + ('-smoke' if smoke else '-full') + '}',
                      r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{lc' + 'r' * len(columns) + '}', r'\toprule',
                      'Model & Seeds & ' + ' & '.join(tex_escape(name) for name, _ in columns) + r' \\', r'\midrule']
            for key, values in rows:
                count = len({record['seed'] for record in values})
                plain = [label(key), str(count)] + [format_values([metric(record, field) for record in values]) for _, field in columns]
                markdown.append('| ' + ' | '.join(plain) + ' |')
                tex = [tex_escape(label(key)), str(count)] + [format_values([metric(record, field) for record in values], True) for _, field in columns]
                latex.append(' & '.join(tex) + r' \\')
            markdown.append('')
            latex += [r'\bottomrule', r'\end{tabular}}', r'\end{table}', '']
    markdown += ['## Per-seed measurements and experimental settings', '',
                 '| Dataset | Model | Posterior | Estimator | Seed | Device | Split | n eval | n gen | Parameters | Fit seconds | Actual epochs | Optimizer steps | Configuration |',
                 '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for record in completed:
        attempt = Path(record['attempt']).resolve()
        relative = attempt.relative_to(root)
        evaluation = record.get('evaluation', {})
        markdown.append('| ' + ' | '.join(str(value) for value in [record['dataset'], record['model'], record.get('posterior_family') or '-', record.get('estimator') or '-',
            record['seed'], record['device'], evaluation.get('evaluation_split'), evaluation.get('n_eval'), evaluation.get('n_gen'),
            record['parameter_count'], f"{record['train_seconds']:.4g}", metric(record, 'epochs_completed'), metric(record, 'optimizer_steps_completed'), f'[effective YAML]({relative.as_posix()}/effective.yml)']) + ' |')
    columns = [('Sliced W1', 'sliced_wasserstein'), ('Predictive RMSE', 'posterior_predictive_rmse'),
               ('Predictive SSIM', 'posterior_predictive_ssim'), ('Latent NMI', 'latent_nmi'),
               ('Latent ARI', 'latent_ari'), ('Generated Vendi', 'generated_vendi'),
               ('Train objective', 'last_train_loss'), ('Validation objective', 'last_validation_loss')]
    markdown += ['', '## Per-seed metrics', '',
                 'Objectives are shown as optimization diagnostics for their own model/stage only, not as comparable quality scores.', '',
                 '| Run / seed / mode | ' + ' | '.join(title for title, _ in columns) + ' |',
                 '| ' + ' | '.join(['---'] * (1 + len(columns))) + ' |']
    for record in completed:
        path = (Path(record['attempt']).resolve() / 'metrics.json').relative_to(root).as_posix()
        name = f"{record['dataset']}/{record['model']}/{record.get('estimator') or '-'} seed {record['seed']} " + ('smoke' if record['smoke_test'] else 'full')
        markdown.append('| ' + f'[{name}]({path})' + ' | ' + ' | '.join(format_values([metric(record, field)]) for _, field in columns) + ' |')
    markdown += ['', '## Figures', '']
    for record in completed:
        markdown += ['### ' + label(group_key(record)) + f" — seed {record['seed']}" + (' (smoke)' if record['smoke_test'] else ''), '']
        for figure in record.get('figures', []):
            path = Path(figure).resolve()
            if path.exists():
                relative = path.relative_to(root).as_posix()
                if path.name in ('comparison.png', 'states_raw.png', 'assignments.png', 'latent.png'):
                    markdown.append(f'![{path.stem}]({relative})')
                else:
                    markdown.append(f'[{path.stem}]({relative})')
        markdown.append('')
    markdown += ['## Failed, incomplete and cached/skipped runs', '']
    if not incomplete:
        markdown += ['No failed or incomplete saved run identities.', '']
    for record in incomplete:
        markdown += [f"- **{record['dataset']}/{record['model']}/{record.get('estimator') or '-'} seed {record['seed']}**: {record.get('status')} at {record.get('stage')}",
                     '```text', record.get('error', 'No completion record yet.'), '```', '']
    for record in completed:
        warning = record.get('metrics', {}).get('training_history_warning')
        if warning:
            markdown += [f"- Training warning for **{record['dataset']}/{record['model']} seed {record['seed']}**: {warning}", '']
    if archived_cnf:
        markdown += ['## Historical Pinwheel CNF runs — excluded from comparisons and totals', '',
                     'Original metrics and checkpoints are retained at their existing paths. These runs are not scheduled by the runner.', '']
        for record in archived_cnf:
            path = Path(record['attempt']).resolve().relative_to(root).as_posix()
            mode = 'smoke' if record.get('smoke_test') else 'full'
            markdown.append(f"- [{mode}, {record.get('estimator') or '-'}, seed {record['seed']}]({path}/): {record['status']}")
        markdown.append('')
    if historical_failures:
        markdown += ['### Earlier failed attempts (subsequent retries shown separately)', '']
        for record in historical_failures:
            path = (Path(record['attempt']).resolve() / 'metrics.json').relative_to(root).as_posix()
            markdown += [f"- [{record['dataset']}/{record['model']} seed {record['seed']}, {Path(record['attempt']).name}]({path}): {record.get('stage')}",
                         '```text', record.get('error', 'Unspecified failure'), '```', '']
    invocation = root / 'last_invocation.json'
    if invocation.exists():
        metadata = json.loads(invocation.read_text())
        active_keys = {(r['dataset'], r['model'], r.get('estimator'), r['seed'], r.get('smoke_test')) for r in records}
        active_jobs = [r for r in metadata['jobs'] if (r['dataset'], r['model'], r.get('estimator'), r['seed'], metadata.get('smoke')) in active_keys]
        counts = {status: sum(r['status'] == status for r in active_jobs) for status in ['completed', 'failed', 'skipped']}
        markdown += [f"Latest invocation (active saved jobs only): {counts}", '']
        for record in active_jobs:
            if record['status'] == 'skipped':
                markdown.append(f"- Cached completion reused: {record['dataset']}/{record['model']}/{record.get('estimator') or '-'} seed {record['seed']}")
    markdown += ['', '## Protocol notes and deviations from the paper', '',
                 'No run is labeled an exact reproduction. Priors, local architectural choices, evaluation counts and split settings are in each effective configuration.', '',
                 'Fixed-prior Mixture-SVAE uses pi at the Dirichlet mean, without an inferred q(pi). GLD-SVAE uses the existing fixed linear-Gaussian prior and a diagonal autoregressive amortized posterior.', '',
                 'GLD-SVAE uses a plain Tanh Gaussian MLP observation decoder rather than the paper\'s FiLM observation network; local architecture sizes and fixed mixture-prior constants are explicit adaptations.', '',
                 'The existing softNMI routine is labeled `repository` because its entropy normalization does not directly implement the appendix equation. It is not substituted with a differently normalized metric.', '',
                 'Pendulum raw latent RMSE has no coordinate alignment. Current cached targets from the repository generator are Cartesian endpoints; angle/velocity plots are not fabricated. Both pixel RMSE and the legacy row-reduction metric are saved.', '',
                 'The SCFM estimators retain the repository mean-over-vector normalization. A cross-product estimate may be negative. Gradient variability uses one fixed minibatch, source and time grid with independently resampled posterior draws, not variation across minibatches.', '',
                 'CUDA peak allocated memory is measured when available. MPS current allocation after fit is recorded, not described as peak memory. Fit timing includes validation and callback IO; end-to-end elapsed time also includes process setup and evaluation.', '']
    notes = sorted({note for record in records for note in record.get('deviations', [])})
    markdown += ['- ' + note for note in notes]
    markdown += ['', '## Observations supported by the saved records', '',
                 f'- {len(completed)} run identities have measured checkpoint evaluations; {len(incomplete)} do not.',
                 '- Empty metric cells mean not applicable or unmeasured, never values copied from the paper.']
    if any(record.get('smoke_test') for record in completed):
        markdown.append('- Smoke results establish execution only; they do not establish estimator superiority, convergence or reproduction quality.')
    for smoke in [True, False]:
        selected = [record for record in completed if record.get('smoke_test') == smoke]
        if selected:
            mode = 'Smoke' if smoke else 'Full'
            times = [record['train_seconds'] for record in selected]
            counts = [record['parameter_count'] for record in selected]
            markdown.append(f'- {mode} recorded fit times range from {min(times):.3g} to {max(times):.3g} seconds; model sizes range from {min(counts):,} to {max(counts):,} parameters. These are measured for the effective configurations shown above.')
    all_keys = sorted({key for record in records for key, value in record.get('metrics', {}).items() if isinstance(value, (float, int)) or value is None}
                      | {'peak_device_memory_bytes', 'mps_allocated_after_bytes', 'epochs_completed', 'optimizer_steps_completed'})
    base_fields = ['dataset', 'model', 'posterior_family', 'estimator', 'seed', 'device', 'status', 'smoke_test', 'train_seconds', 'elapsed_seconds', 'parameter_count', 'checkpoint', 'execution_status', 'code_hash', 'identity_hash', 'record_type', 'attempt', 'stage', 'error']
    fields = base_fields + all_keys
    with (root / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {field: record.get(field) for field in base_fields}
            row['record_type'] = 'current'
            row['execution_status'] = record['status']
            if invocation.exists():
                recent = json.loads(invocation.read_text())
                if recent.get('smoke') == record.get('smoke_test'):
                    match = next((job for job in recent['jobs'] if all(job.get(k) == record.get(k) for k in ['dataset', 'model', 'estimator', 'seed'])), None)
                    if match:
                        row['execution_status'] = match['status']
            if record.get('status') == 'completed':
                row.update({field: metric(record, field) for field in all_keys})
            for field in ['epochs_completed', 'optimizer_steps_completed']:
                row[field] = metric(record, field)
            writer.writerow(row)
        for mode in ['full', 'smoke']:
            plan_path = root / (mode + '_plan.json')
            if not plan_path.exists():
                continue
            for entry in json.loads(plan_path.read_text())['jobs']:
                if historical_pinwheel_cnf(entry['job']['dataset'], entry['job']['model'], entry['config']):
                    continue
                job = dict(entry['job'])
                family = posterior_family(job['model'], entry['config'])
                if job['dataset'] == 'pinwheel' and job['model'] == 'sfa' and family == 'cnf':
                    job['model'] = 'sfa_cnf'
                if any(all(r.get(k) == job.get(k) for k in ['dataset', 'model', 'estimator']) and r['seed'] == entry['seed']
                       and r.get('smoke_test') == (mode == 'smoke') and r.get('config') == entry['config']
                       and (not entry.get('device') or entry['device'] == r.get('device')) for r in records):
                    continue
                writer.writerow(dict(dataset=job['dataset'], model=job['model'], posterior_family=family, estimator=job.get('estimator'), seed=entry['seed'],
                                     device=entry.get('device', json.loads(plan_path.read_text())['device']), code_hash=entry.get('code_hash'), smoke_test=mode == 'smoke',
                                     status='blocked' if entry['data']['blockers'] else 'pending', execution_status='not_attempted', record_type='planned', error='; '.join(entry['data']['blockers'])))
        for record in historical_failures:
            row = {field: record.get(field) for field in base_fields}
            row.update(record_type='historical_attempt', execution_status='failed')
            for field in ['epochs_completed', 'optimizer_steps_completed']:
                row[field] = metric(record, field)
            writer.writerow(row)
    (root / 'summary.md').write_text('\n'.join(markdown) + '\n')
    (root / 'summary.tex').write_text('\n'.join(latex) + '\n')
    aggregate_fields = ['dataset', 'model', 'estimator', 'device', 'smoke_test', 'split', 'protocol', 'posterior_family', 'metric', 'n_seeds', 'mean', 'sample_std']
    with (root / 'summary_aggregated.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate_fields)
        writer.writeheader()
        for key, values in groups.items():
            for field in sorted(set(all_keys) | {'train_seconds', 'elapsed_seconds', 'parameter_count'}):
                measured = [metric(record, field) for record in values if metric(record, field) is not None]
                if measured:
                    writer.writerow(dict(zip(aggregate_fields, list(key) + [field, len(measured), mean(measured),
                        stdev(measured) if len(measured) > 1 else None])))
    comparison_figures(completed, root)
    model_panels(completed, root)
    metric_figures(completed, root)
    from paper_report import write_paper_comparison
    write_paper_comparison(root, records)
    print(f'Reports: {root / "summary.md"}, summary.tex, summary.csv')
    return records


def comparison_figures(records, root):
    import matplotlib.pyplot as plt
    for smoke in [True, False]:
        selected = [record for record in records if record.get('smoke_test') == smoke]
        if not selected:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        for dataset, ax in zip(['pinwheel', 'mnist', 'rnaseq', 'pendulum'], axes.flat):
            groups = {}
            for record in selected:
                if record['dataset'] == dataset and metric(record, 'sliced_wasserstein') is not None:
                    groups.setdefault(group_key(record), []).append(record)
            for key, values in groups.items():
                seconds = [record['train_seconds'] for record in values]
                quality = [metric(record, 'sliced_wasserstein') for record in values]
                timing, score = seed_interval(values, 'train_seconds'), seed_interval(values, 'sliced_wasserstein')
                ax.errorbar(timing['mean'], score['mean'], xerr=timing['ci_half_width'],
                            yerr=score['ci_half_width'], marker='o', capsize=2,
                            label=label(key) + f" n={score['n']}")
            ax.set(title=dataset, xlabel='Fit seconds', ylabel='Sliced Wasserstein ↓')
            if groups:
                ax.legend(fontsize=6)
        fig.suptitle('Smoke execution diagnostics only' if smoke else 'Sample quality and compute; 95% Student t CI for n ≥ 2')
        fig.tight_layout()
        path = root / ('quality_vs_time_smoke.png' if smoke else 'quality_vs_time.png')
        fig.savefig(path, dpi=150)
        plt.close(fig)
        with (root / 'summary.md').open('a') as handle:
            handle.write(f'\n![Quality versus fit time]({path.name})\n')


def model_panels(records, root):
    """Contact sheets of saved model diagnostics; one labeled seed per row."""
    import matplotlib.pyplot as plt
    for smoke in [True, False]:
        for dataset in ['pinwheel', 'mnist', 'rnaseq', 'pendulum']:
            groups = {}
            for record in sorted(records, key=lambda r: r['seed']):
                path = Path(record['attempt']) / 'figures' / ('unconditional.png' if dataset == 'rnaseq' else 'comparison.png')
                if not path.is_file():
                    path = path.with_name('unconditional.png')
                if record['smoke_test'] == smoke and record['dataset'] == dataset and path.is_file():
                    groups.setdefault(group_key(record), (record, path))
            for ablation in [False, True]:
                rows = [(key, value) for key, value in groups.items() if not ablation or value[0]['model'] == 'sfa']
                if not rows or (ablation and dataset not in ('pinwheel', 'mnist')):
                    continue
                columns = 2 if dataset != 'mnist' else 1
                height = (len(rows) + columns - 1) // columns
                fig, axes = plt.subplots(height, columns, figsize=(14, 3.5 * height), squeeze=False)
                for ax in axes.flat:
                    ax.axis('off')
                for ax, (key, (record, path)) in zip(axes.flat, rows):
                    ax.imshow(plt.imread(path))
                    family = record.get('posterior_family')
                    ax.set_title(f"{record['model']}/{record.get('estimator') or '-'}" + (f' ({family})' if family else '') + f" — seed {record['seed']}", fontsize=9)
                title = ('Estimator' if ablation else 'Model') + ' comparison — ' + dataset
                fig.suptitle(title + (' (smoke only)' if smoke else ' (example samples, not seed averages)'))
                fig.tight_layout(rect=(0, 0, 1, .98))
                path = root / f"{dataset}_{'estimators' if ablation else 'models'}{'_smoke' if smoke else ''}.png"
                fig.savefig(path, dpi=140)
                plt.close(fig)
                with (root / 'summary.md').open('a') as handle:
                    handle.write(f'\n![{title}]({path.name})\n')


def metric_figures(records, root):
    import matplotlib.pyplot as plt
    quality = {
        'pinwheel': ['w1_empirical', 'latent_nmi', 'mixture_nmi', 'generated_vendi'],
        'mnist': ['posterior_predictive_ssim', 'generated_vendi', 'latent_nmi', 'latent_ari'],
        'rnaseq': ['generated_vendi', 'latent_nmi', 'latent_ari', 'gene_mean_rmse'],
        'pendulum': ['posterior_predictive_rmse', 'rmse_z_raw', 'frame_delta_wasserstein', 'acceleration_wasserstein'],
    }
    for smoke in [True, False]:
        for dataset, quality_keys in quality.items():
            selected = [r for r in records if r['dataset'] == dataset and r['smoke_test'] == smoke]
            if not selected:
                continue
            groups = {}
            for record in selected:
                groups.setdefault(group_key(record), []).append(record)
            for name, keys in [('quality', quality_keys), ('compute', ['train_seconds', 'parameter_count', 'gradient_variance'])]:
                fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 5), squeeze=False)
                for ax, field in zip(axes.flat, keys):
                    rows = [(key, values) for key, values in groups.items() if any(metric(r, field) is not None for r in values)]
                    for index, (key, values) in enumerate(rows):
                        measured = [metric(r, field) for r in values if metric(r, field) is not None]
                        stats = seed_interval(values, field)
                        ax.bar(index, stats['mean'], yerr=stats['ci_half_width'], capsize=3, alpha=.65)
                        ax.scatter([index] * len(measured), measured, s=12, c='black', zorder=3)
                    ax.set_xticks(range(len(rows)))
                    ax.set_xticklabels([key[1] + '/' + key[2] + (f' ({key[7]})' if key[7] != '-' else '')
                                        + f" n={seed_interval(values, field)['n']}" for key, values in rows], rotation=65, ha='right', fontsize=7)
                    ax.set_title(field.replace('_', ' '), fontsize=10)
                    ax.set_ylabel('Measured value; dots = seeds; bars = 95% CI')
                    if not rows:
                        ax.text(.5, .5, 'Not measured / applicable', transform=ax.transAxes, ha='center')
                fig.suptitle(dataset + (' — smoke execution only' if smoke else ' — 95% Student t CI where n ≥ 2; n=1 exploratory'))
                fig.tight_layout()
                path = root / f"{dataset}_{name}{'_smoke' if smoke else ''}.png"
                fig.savefig(path, dpi=150)
                plt.close(fig)
                with (root / 'summary.md').open('a') as handle:
                    handle.write(f'\n![{dataset} {name}]({path.name})\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    make_report(parser.parse_args().results)
