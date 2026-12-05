"""Small numerical checks for the structured baselines and unified workflow."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src_sfa'), str(ROOT / 'scripts')]
from models.structured_vae import MixtureSVAE, GLDSVAE, gaussian_kl
from scfm import matching_loss
from sfa import GaussianPrior, FlowMatchingLoss
from sfa_discrete import CatNF_fixed, GaussianMixtureComponent, FlowMatchingLossMixture
from run_experiments import experiment_matrix, prepare_config, run_job, job_seeds, main as experiment_main
from make_report import make_report, format_values


class StructuredModelTests(unittest.TestCase):
    def test_gaussian_kl_and_mixture_shapes_gradients_and_overfit(self):
        torch.manual_seed(7)
        mean, scale = torch.randn(4, 3), torch.rand(4, 3) + .2
        prior_mean, prior_scale = torch.zeros(3), torch.ones(3)
        expected = torch.distributions.kl_divergence(
            torch.distributions.Normal(mean, scale),
            torch.distributions.Normal(prior_mean, prior_scale)).sum(-1)
        torch.testing.assert_close(gaussian_kl(mean, scale, prior_mean, prior_scale), expected)
        model = MixtureSVAE(2, 1, 3, [12], prior_scale=1.)
        x = torch.ones(8, 2) * .3
        logits, means, scales = model.posterior(x)
        self.assertEqual(means.shape, (8, 3, 1))
        self.assertEqual(scales.shape, means.shape)
        torch.testing.assert_close(logits.softmax(-1).sum(-1), torch.ones(8))
        self.assertTrue((scales > 0).all())
        optimizer = torch.optim.Adam(model.parameters(), lr=.015)
        before = None
        for step in range(80):
            # Fixed draws make this an optimization regression, not a stochastic
            # claim about convergence on the full experiment.
            torch.manual_seed(44)
            loss, terms = model.loss(x)
            if before is None:
                before = loss.item()
            optimizer.zero_grad()
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            optimizer.step()
        self.assertLess(loss.item(), before)
        self.assertEqual(model.generate(5).shape, (5, 2))
        self.assertEqual(set(terms), {'reconstruction_loss', 'gaussian_kl', 'categorical_kl'})
        self.assertEqual(model.alpha.dtype, torch.float32)

    def test_sequential_elbo_and_tiny_fit(self):
        torch.manual_seed(8)
        model = GLDSVAE(9, 2, [12], context_dim=8, position_dim=4)
        x = torch.ones(3, 4, 1, 3, 3) * .2
        z, means, scales, kls = model.posterior(x)
        self.assertEqual(z.shape, (3, 4, 2))
        self.assertEqual(means.shape, scales.shape)
        self.assertEqual(kls.shape, (3, 4))
        self.assertEqual(model.prior.A.shape, (2, 2))
        self.assertEqual(model.observation(z)[0].shape, (3, 4, 9))
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        before = None
        for step in range(40):
            torch.manual_seed(45)
            loss, _ = model.loss(x)
            before = loss.item() if before is None else before
            optimizer.zero_grad()
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            optimizer.step()
        self.assertLess(loss.item(), before)
        self.assertEqual(model.generate(5, 4).shape, (5, 4, 9))
        restored = copy.deepcopy(model)
        restored.load_state_dict(model.state_dict())
        torch.manual_seed(42)
        generated = model.generate(2, 4)
        torch.manual_seed(42)
        torch.testing.assert_close(restored.generate(2, 4), generated)


class EstimatorTests(unittest.TestCase):
    def test_variance_identity_and_unbiased_cross(self):
        generator = torch.Generator().manual_seed(7)
        mean = torch.tensor([.4, -.6, 1.2], dtype=torch.float64)
        scale = torch.tensor([.7, 1.1, .2], dtype=torch.float64)
        target = torch.tensor([.1, -.2, .5], dtype=torch.float64)
        draws = mean + scale * torch.randn(4, 100000, 3, generator=generator, dtype=torch.float64)
        objective = (mean - target).square().mean().item()
        covariance_trace_per_dimension = scale.square().mean().item()
        for k, estimator in [(1, 'single'), (4, 'mean4')]:
            actual = matching_loss(list(draws[:k]), target, estimator).item()
            self.assertAlmostEqual(actual, objective + covariance_trace_per_dimension / k, delta=.015)
        self.assertAlmostEqual(matching_loss(list(draws[:2]), target, 'cross').item(), objective, delta=.015)
        a = torch.tensor([[2., -1.], [3., 4.]])
        b = -a
        loss = matching_loss([a, b], torch.zeros_like(a), 'cross')
        self.assertEqual(loss.item(), -7.5)  # vector mean, then batch mean

    def test_continuous_and_joint_mixture_gradients(self):
        class Velocity(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Linear(4, 2)
            def forward(self, t, x, z):
                return self.net(torch.cat((x, z), -1))
        x = torch.randn(6, 2)
        t = torch.linspace(.1, .9, 6)
        source = torch.randn_like(x)
        for estimator in ['single', 'mean4', 'cross']:
            posterior = GaussianPrior(2, 2, hidden_features=[8])
            velocity = Velocity()
            objective = FlowMatchingLoss(velocity, posterior, None, fixz=True, estimator=estimator)
            objective(x, times=t, source=source).backward()
            for network in [posterior, velocity]:
                self.assertGreater(sum(p.grad.abs().sum().item() for p in network.parameters()), 0)
            assignment = CatNF_fixed(2, 3, freqs=0, hidden_features=[8])
            posterior = GaussianMixtureComponent(3, 2, 2, freqs=0, hidden_dim=3, hidden_features=[8])
            velocity = Velocity()
            objective = FlowMatchingLossMixture(velocity, assignment, posterior, None, None,
                estimator=estimator, posterior_conditioning='categorical')
            objective(x, times=t, source=source).backward()
            for network in [assignment, posterior, velocity]:
                self.assertGreater(sum(p.grad.abs().sum().item() for p in network.parameters()), 0)
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in network.parameters()))
            self.assertTrue(assignment.hard)
            self.assertFalse(posterior.sort_context)

    def test_original_single_matches_reference_and_shared_conditioning(self):
        class Velocity(nn.Module):
            def forward(self, t, x, z):
                return x + z
        posterior = GaussianPrior(2, 2, hidden_features=[8])
        objective = FlowMatchingLoss(Velocity(), posterior, None, fixz=True)
        x = torch.randn(4, 2)
        torch.manual_seed(44)
        t = torch.rand(len(x))
        noise = torch.randn_like(x)
        xt = (1 - t[:, None]) * x + (objective.sig_min + (1 - objective.sig_min) * t[:, None]) * noise
        target = (1 - objective.sig_min) * noise - x
        z = posterior(xt, t).rsample()
        expected = (xt + z - target).square().mean() + objective.alpha * z.square().mean()
        torch.manual_seed(44)
        torch.testing.assert_close(objective(x), expected, atol=0, rtol=0)
        objective.estimator = 'mean4'
        with patch.object(posterior, 'forward', wraps=posterior.forward) as calls:
            objective(x, times=t, source=noise)
        self.assertEqual(calls.call_count, 4)
        for call in calls.call_args_list:
            torch.testing.assert_close(call.args[0], xt)
            torch.testing.assert_close(call.args[1], t)


class WorkflowTests(unittest.TestCase):
    def test_timer_remembers_accelerator_after_lightning_teardown(self):
        from evaluation_baselines import TrainingTimer
        timer = TrainingTimer()
        with patch('evaluation_baselines.synchronize'), patch('torch.mps.current_allocated_memory', return_value=128):
            timer.on_fit_start(None, NS(device=torch.device('mps')))
            timer.on_fit_end(None, NS(device=torch.device('cpu')))
        self.assertEqual(timer.memory['mps_allocated_after_bytes'], 128)
        self.assertIsNone(timer.memory['peak_device_memory_bytes'])

    def test_complete_matrix(self):
        jobs = experiment_matrix()
        self.assertEqual(len(jobs), 32)
        self.assertEqual(sum(3 if j['dataset'] in ('pinwheel', 'mnist') else 1 for j in jobs), 78)
        self.assertEqual({j['config'] for j in jobs if j['dataset'] == 'pinwheel' and j['model'] == 'sfa'}, {'pinwheel_gaussian.yml'})
        self.assertEqual([(j['config'], j['estimator']) for j in jobs if j['model'] == 'sfa_cnf'], [('pinwheel.yml', 'single')])
        for dataset in ['pinwheel', 'mnist']:
            for model in ['sfa', 'mixture_sfa_joint']:
                self.assertEqual({j['estimator'] for j in jobs if j['dataset'] == dataset and j['model'] == model},
                                 {'single', 'mean4', 'cross'})

    def test_full_budgets_and_matched_estimator_settings(self):
        import yaml
        with tempfile.TemporaryDirectory() as directory:
            args = NS(output=Path(directory), force=False, smoke=False, split='test', data_root=Path('data'),
                      pendulum_test_root=None, eval_samples=None)
            for dataset in ['pinwheel', 'mnist']:
                configs = []
                for job in experiment_matrix():
                    if job['dataset'] == dataset and job['model'] == 'sfa':
                        config = prepare_config(job, 123, args)
                        with (ROOT / 'configs' / job['config']).open() as handle:
                            original = yaml.safe_load(handle)
                        self.assertEqual(config['training']['n_epochs'], original['training']['n_epochs'])
                        self.assertEqual(config['training']['batch_size'], original['training']['batch_size'])
                        config.pop('scfm_estimator')
                        configs.append(config)
                self.assertEqual(configs[0], configs[1])
                self.assertEqual(configs[1], configs[2])
            args.smoke, args.eval_samples = True, 20
            config = prepare_config(experiment_matrix()[0], 123, args)
            self.assertEqual(config['evaluation']['n_samples'], 20)

    def test_resume_and_failed_job_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            args = NS(output=Path(directory), force=False, smoke=True, split='test', data_root=Path('data'),
                      pendulum_test_root=None, eval_samples=None)
            job = experiment_matrix()[0]
            config = prepare_config(job, 123, args)
            identity = dict(job=job, config=config, seed=123, device='cpu', code_hash='test-code', smoke=True, data_sources={})
            run = Path(directory) / 'smoke/pinwheel/vae/seed_123'
            run.mkdir(parents=True)
            checkpoint = run / 'test.ckpt'
            checkpoint.touch()
            record = dict(status='completed', identity_hash=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                          checkpoint=str(checkpoint))
            (run / 'metrics.json').write_text(json.dumps(record))
            with patch('run_experiments.run_command', side_effect=RuntimeError('intentional test failure')) as command:
                self.assertEqual(run_job(job, 123, args, torch.device('cpu'), 'test-code'), 'skipped')
                command.assert_not_called()
                args.force = True
                self.assertEqual(run_job(job, 123, args, torch.device('cpu'), 'test-code'), 'failed')
            failure = json.loads((run / 'metrics.json').read_text())
            self.assertEqual(failure['status'], 'failed')
            self.assertEqual(failure['metrics'], {})
            self.assertIn('intentional test failure', failure['error'])
            self.assertTrue(checkpoint.exists())
            with patch('run_experiments.prepare_config', side_effect=ValueError('bad input configuration')):
                self.assertEqual(run_job(job, 123, args, torch.device('cpu'), 'test-code'), 'failed')
            self.assertEqual(json.loads((run / 'metrics.json').read_text())['stage'], 'configuration')

    def test_full_dataset_resolution_and_smoke_isolation(self):
        from dataloader.dataloader_mnist import official_train_indices
        dataset = type('OfficialPool', (), {'__len__': lambda self: 60000})()
        train, validation = official_train_indices(dataset, 123)
        self.assertEqual((len(train), len(validation)), (54000, 6000))
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(len(set(train) | set(validation)), 60000)
        with tempfile.TemporaryDirectory() as directory:
            args = NS(output=Path(directory), force=False, smoke=False, split='test', data_root=Path('data'),
                      pendulum_test_root=None, eval_samples=None, seeds=None)
            for job in experiment_matrix():
                full = prepare_config(job, 123, args)
                self.assertNotIn('--smoke-test', __import__('run_experiments').train_command(job, 123, 'cpu', Path(directory), False))
                if job['dataset'] == 'mnist':
                    self.assertTrue(full['data']['full_training_pool'])
                    self.assertEqual(full['evaluation']['n_samples'], 1000)
                    if job['model'] == 'vae' and (ROOT / 'data/MNIST/raw/train-images-idx3-ubyte').is_file():
                        from runner_baselines import baseline_dataloaders
                        from utils import dict2namespace
                        train_loader, val_loader = baseline_dataloaders(dict2namespace(full))
                        self.assertEqual(len(train_loader.sampler), 54000)
                        self.assertEqual(len(val_loader.sampler), 6000)
                        self.assertFalse(train_loader.drop_last)
                        self.assertFalse(val_loader.drop_last)
                if job['dataset'] == 'rnaseq':
                    self.assertEqual(full['data']['size'], 5000)
                if job['dataset'] == 'pendulum':
                    self.assertEqual((full['data']['samplesize'], full['data']['Stotal'], full['data']['S'], full['data']['p']), (200, 100, 40, 10))
                    self.assertEqual(full['evaluation']['split'], 'test')
                self.assertEqual(len(job_seeds(job, args)), 3 if job['dataset'] in ('pinwheel', 'mnist') else 1)

    def test_dry_run_never_executes_training(self):
        import contextlib, io
        with tempfile.TemporaryDirectory() as directory, patch('run_experiments.run_command') as command, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(experiment_main(['--all', '--dry-run', '--device', 'cpu', '--output', directory]), 0)
            command.assert_not_called()
            plan = json.loads((Path(directory) / 'full_plan.json').read_text())
            self.assertEqual(len(plan['jobs']), 78)
            self.assertFalse((Path(directory) / 'full').exists())
            self.assertTrue(all(entry['schedule']['max_steps'] == -1 for entry in plan['jobs']))
            self.assertTrue(all(entry['schedule']['limit_train_batches'] == 1. for entry in plan['jobs']))
            self.assertEqual(experiment_main(['--dataset', 'mnist', '--models', 'sfa', '--dry-run', '--device', 'cpu', '--output', directory]), 0)
            self.assertEqual(len(json.loads((Path(directory) / 'full_plan.json').read_text())['jobs']), 78)
            mnist = [entry for entry in plan['jobs'] if entry['job']['dataset'] == 'mnist']
            self.assertEqual({entry['config']['evaluation']['seed'] for entry in mnist}, {123})
            for entry in mnist:
                command = entry['evaluation_command']
                self.assertEqual(command[command.index('--seed') + 1], '123')
            for overrides in [['--smoke'], ['--dataset', 'mnist'], ['--models', 'vae'], ['--seeds', '123'], ['--eval-samples', '16']]:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    experiment_main(['--all', '--dry-run'] + overrides)

    def test_epoch_scheduler_advances_at_epoch_cadence(self):
        from test_mps_compat import mixture_module
        module = mixture_module(torch.float32)
        module.config.data.samplesize = 5400
        module.config.training.batch_size = 256
        module.config.training.epoch_scheduler = True
        _, schedulers = module.configure_optimizers()
        scheduler = schedulers[0]['scheduler']
        self.assertEqual(scheduler.len_loader, 1)
        for _ in range(3):
            scheduler.optimizer.step()
            scheduler.step()
        self.assertEqual(scheduler.lr_scheduler.last_epoch, 1)

    def test_completion_record_is_not_truncated_on_storage_failure(self):
        from run_experiments import write_json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'metrics.json'
            write_json(path, {'status': 'completed'})
            with patch.object(Path, 'write_text', side_effect=OSError(28, 'No space left on device')):
                with self.assertRaises(OSError):
                    write_json(path, {'status': 'running'})
            self.assertEqual(json.loads(path.read_text()), {'status': 'completed'})

    def test_short_checkpoint_cannot_complete_full_job(self):
        with tempfile.TemporaryDirectory() as directory:
            args = NS(output=Path(directory), force=False, smoke=False, split='test', data_root=Path('data'),
                      pendulum_test_root=None, eval_samples=None)
            def fake_training(command, log, env):
                checkpoint = Path(log).parent / 'partial.ckpt'
                checkpoint.touch()
                summary_dir = Path(log).parent / 'exp/logs/pinwheel_vae'
                summary_dir.mkdir(parents=True)
                (summary_dir / 'summary.json').write_text(json.dumps(dict(checkpoint=str(checkpoint), training_seconds=1., parameters=1,
                    phase_progress={'vae': {'epochs_completed': 1, 'stop_reason': 'max_epochs', 'optimizer_steps_completed': 2}})))
            with patch('run_experiments.run_command', side_effect=fake_training):
                self.assertEqual(run_job(experiment_matrix()[0], 123, args, torch.device('cpu'), 'test-code'), 'failed')
            result = json.loads((Path(directory) / 'full/pinwheel/vae/seed_123/metrics.json').read_text())
            self.assertIn('Incomplete training budget', result['error'])
            self.assertEqual(result['training_progress']['vae']['epochs_completed'], 1)

    def test_report_uses_only_completed_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed, status, value in [(1, 'completed', 2.), (2, 'failed', 999.)]:
                path = root / 'smoke/pinwheel/vae' / f'seed_{seed}'
                path.mkdir(parents=True)
                record = dict(dataset='pinwheel', model='vae', estimator=None, seed=seed, status=status,
                    device='cpu', smoke_test=True, attempt=str(path), parameter_count=7, train_seconds=1.,
                    elapsed_seconds=2., metrics={'w1_empirical': value}, evaluation={'evaluation_split': 'test'})
                (path / 'metrics.json').write_text(json.dumps(record))
            make_report(root)
            markdown = (root / 'summary.md').read_text()
            self.assertNotIn('999', markdown)
            with (root / 'summary.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[1]['w1_empirical'], '')
            self.assertEqual(format_values([2.]), '2')
            self.assertIn('±', format_values([1., 3.]))
            self.assertIn('\\toprule', (root / 'summary.tex').read_text())


if __name__ == '__main__':
    unittest.main()
