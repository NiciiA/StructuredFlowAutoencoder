"""Split integrity, real file-format IO, metrics, and small CPU/MPS baseline runs."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src_sfa'))
from baseline_fixtures import make_rna, make_pendulum, extended_config
from dataloader.dataloader_baselines import rna_datasets, pendulum_datasets
from evaluation_baselines import evaluation_data, evaluate_baseline, vendi_score
from runner_baselines import VAERunner, LatentFMRunner, FMRunner, BaselineLightningModule
from compare import compare, SFAEvaluation
from utils import dict2namespace

RNA_AVAILABLE = all(importlib.util.find_spec(name) for name in ('anndata', 'scanpy'))


def pendulum_fixture(root):
    for name, n, seed in [('train', 4, 11), ('val', 3, 22), ('test', 2, 33)]:
        make_pendulum(Path(root) / name, n=n, seed=seed)


class SplitAndMetricTests(unittest.TestCase):
    def test_missing_data_is_an_error(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                rna_datasets(dict2namespace(extended_config('RNA', root)))
            with self.assertRaises(FileNotFoundError):
                pendulum_datasets(dict2namespace(extended_config('PENDULUM', root)))

    @unittest.skipUnless(RNA_AVAILABLE, 'Install requirements-baselines-rna.txt for H5AD tests')
    def test_rna_membership_preprocessing_and_gene_schema(self):
        with tempfile.TemporaryDirectory() as root:
            values = make_rna(Path(root) / 'rna')
            config = dict2namespace(extended_config('RNA', root))
            datasets = rna_datasets(config)
            self.assertEqual(datasets['train'].indices, list(range(48)))
            self.assertEqual(datasets['validation'].indices, list(range(48, 64)))
            self.assertEqual(datasets['test'].indices, list(range(64, 80)))
            np.testing.assert_array_equal(datasets['train'][0][0].numpy(), values[0])
            self.assertEqual(datasets['train'][0][1].dtype, torch.int64)
            self.assertEqual(config.data.cell_types, ['T cell', 'B cell', 'NK cell'])
            x_val, _ = evaluation_data(config, 123, 8)
            config.evaluation.split = 'test'
            x_test, _ = evaluation_data(config, 123, 8)
            self.assertFalse(torch.equal(x_val, x_test))
            config.data.split_manifest['train']['ids_hash'] = 'different-cell-membership'
            with self.assertRaisesRegex(ValueError, 'membership'):
                rna_datasets(config)
            config.data.gene_names_hash = 'wrong-gene-order'
            with self.assertRaisesRegex(ValueError, 'gene order'):
                rna_datasets(config)

    def test_pendulum_source_splits_and_whole_window_layout(self):
        with tempfile.TemporaryDirectory() as root:
            pendulum_fixture(root)
            config = dict2namespace(extended_config('PENDULUM', root))
            datasets = pendulum_datasets(config)
            x, state, indices = datasets['train'][0]
            self.assertEqual(tuple(x.shape), (4, 1, 4, 4))
            self.assertEqual(tuple(state.shape), (4, 2))
            torch.testing.assert_close(indices, torch.arange(4) / 8)
            self.assertEqual(len(datasets['train']), 4 * 5)
            self.assertEqual(len(datasets['validation']), 3 * 5)
            first = evaluation_data(config, 123, 8)
            second = evaluation_data(config, 123, 8)
            torch.testing.assert_close(first[0], second[0])
            config.data.test_root = None
            config.evaluation.split = 'test'
            with self.assertRaisesRegex(ValueError, 'unavailable'):
                evaluation_data(config, 123, 8)
            shutil.copyfile(Path(root) / 'train/pendulum.npz', Path(root) / 'val/pendulum.npz')
            with self.assertRaisesRegex(ValueError, 'overlap'):
                pendulum_datasets(config)

    def test_vendi_known_spectra(self):
        self.assertAlmostEqual(vendi_score(np.eye(5)), 5.)
        self.assertAlmostEqual(vendi_score(np.ones((5, 3))), 1.)
        # Verify the equivalent dual form on a full-rank rectangular example.
        x = np.random.default_rng(4).normal(size=(8, 3))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        eigenvalues = np.linalg.eigvalsh(x.T @ x / len(x))
        expected = np.exp(-(eigenvalues * np.log(eigenvalues)).sum())
        self.assertAlmostEqual(vendi_score(x), expected)

    def test_temporal_metrics_and_no_unaligned_state_score(self):
        config = dict2namespace(extended_config('PENDULUM', '/unused'))
        config.data.logit_transform = False
        sequence = torch.arange(4, dtype=torch.float32)[None, :, None, None, None].expand(4, 4, 1, 4, 4)
        model = NS(config=config, device=torch.device('cpu'), dtype=torch.float32,
                   encode=lambda x: None, reconstruct=lambda x: None,
                   generate=lambda n: sequence[:n])
        metrics, _ = evaluate_baseline(model, sequence, torch.zeros(4, 4, 2), n_gen=4, projections=4)
        self.assertEqual(metrics['generated_frame_delta_rms'], 1.)
        self.assertEqual(metrics['generated_acceleration_rms'], 0.)
        self.assertEqual(metrics['frame_delta_wasserstein'], 0.)
        self.assertIsNone(metrics['latent_recovery_rmse'])
        self.assertIsNone(metrics['latent_nmi'])


class ExtendedTrainingChecks:
    device = 'cpu'

    def run_dataset(self, dataset):
        if dataset == 'RNA' and not RNA_AVAILABLE:
            self.skipTest('Install requirements-baselines-rna.txt for RNA training tests')
        with tempfile.TemporaryDirectory() as root:
            if dataset == 'RNA':
                make_rna(Path(root) / 'rna')
            else:
                pendulum_fixture(root)
            paths = []
            for kind, runner_cls in [('vae', VAERunner), ('latentfm', LatentFMRunner), ('fm', FMRunner)]:
                config_dict = extended_config(dataset, root, self.device)
                config = dict2namespace(config_dict)
                prefix = 'hvg' if dataset == 'RNA' else 'pendulum'
                output = Path(root) / (prefix + '_' + kind)
                args = NS(seed=123, runner=prefix + '_' + kind, log_path=str(output),
                          smoke_test=True, resume_training=False, checkpoint=None, test=False)
                kwargs = dict(accelerator=self.device, devices=1, strategy='auto', precision='32-true')
                with patch('runner_baselines.trainer_device_kwargs', return_value=kwargs):
                    runner = runner_cls(args, config)
                    runner.train()
                report = json.loads((output / 'summary.json').read_text())
                metrics = json.loads((output / 'evaluation.json').read_text())
                self.assertGreater(report['parameters'], 0)
                self.assertGreater(report['training_seconds'], 0)
                self.assertEqual(set(report['phase_seconds']), {'autoencoder', 'flow'} if kind == 'latentfm' else {kind})
                for filename in ['last.ckpt', 'loss.png', 'samples/generated.png', 'samples/generated.npz']:
                    self.assertTrue((output / filename).is_file(), filename)
                checkpoint = report['checkpoint']
                args.test = True
                args.checkpoint = checkpoint
                reloaded_runner = runner_cls(args, config)
                reloaded_runner.sample()
                test_metrics = json.loads((output / 'evaluation.json').read_text())
                self.assertEqual(test_metrics['evaluation_split'], 'test')
                restored = BaselineLightningModule.load_from_checkpoint(checkpoint, map_location='cpu')
                if kind == 'latentfm':
                    self.assertEqual(restored.stage, 'flow')
                    self.assertFalse(any(p.requires_grad for p in restored.model.autoencoder.parameters()))
                with torch.no_grad():
                    generated = restored.generate(4)
                expected = (4, 12) if dataset == 'RNA' else (4, 4, 1, 4, 4)
                self.assertEqual(tuple(generated.shape), expected)
                self.assertTrue(torch.isfinite(generated).all())
                if dataset == 'RNA':
                    self.assertGreaterEqual(metrics['generated_vendi'], 1. - 1e-6)
                    self.assertTrue((output / 'samples/latent.png').exists() == (kind != 'fm'))
                else:
                    self.assertIsNone(metrics['latent_recovery_rmse'])
                    self.assertTrue(np.isfinite(metrics['frame_delta_wasserstein']))
                if kind != 'fm':
                    self.assertTrue(np.isfinite(metrics['reconstruction_rmse']))
                paths.append(checkpoint)
            rows = compare(paths, Path(root) / 'comparison.csv', max_samples=8, n_gen=4, projections=4, split='test')
            self.assertEqual(len({r['evaluation_fingerprint'] for r in rows}), 1)
            self.assertTrue(all(r['evaluation_split'] == 'test' for r in rows))

    def test_native_pendulum_inference_adapter(self):
        from runner_pendulum import PENDULUMRunner, FlowMatchingLightningModule
        with tempfile.TemporaryDirectory() as root:
            for name, n, seed in [('train',4,11), ('val',3,22), ('test',2,33)]:
                make_pendulum(Path(root) / name, n=n, p=10, seed=seed)
            with (ROOT / 'configs/pendulum.yml').open() as handle:
                raw = yaml.safe_load(handle)
            raw['data'].update(extended_config('PENDULUM', root)['data'])
            # The original SFA runner fixes its image embedding at 100 features.
            raw['data']['p'] = 10
            raw['model'].update(ngf=8, depth=1, freqs=2, cnn=False)
            raw['flow'].update(ngf=8, depth=0, freqs=2)
            raw['evaluation'] = dict(split='test')
            raw['device'] = self.device
            config = dict2namespace(raw)
            runner = PENDULUMRunner(NS(log_path=str(Path(root) / 'sfa')), config)
            module = FlowMatchingLightningModule(runner.vt, runner.rt, runner.prior, config, NS())
            module._trainer = NS(strategy=NS(root_device=torch.device(self.device)))
            module.setup('test')
            module._trainer = None
            module.eval()
            adapter = SFAEvaluation(module, config, mixture=False)
            x, y, indices = evaluation_data(config, 123, 4, return_indices=True)
            adapter.indices = indices
            metrics, samples = evaluate_baseline(adapter, x, y, n_gen=4, projections=4)
            self.assertEqual(tuple(samples.shape), (4,4,1,10,10))
            self.assertTrue(np.isfinite(metrics['reconstruction_rmse']))
            self.assertTrue(np.isfinite(metrics['sliced_wasserstein']))

    def test_default_dimensions_fit_and_generate(self):
        # Full configured dimensions, two artificial examples, one gradient pass.
        # This checks 5,000 genes and 40x10x10 trajectories without a full dataset run.
        for name in ['mnist_fm', 'hvg_vae', 'hvg_latentfm', 'hvg_fm',
                     'pendulum_vae', 'pendulum_latentfm', 'pendulum_fm']:
            with self.subTest(runner=name):
                with (ROOT / 'configs' / (name + '.yml')).open() as handle:
                    config = yaml.safe_load(handle)
                config.update(device=self.device, seed=123)
                config['sample']['steps'] = 2
                kind = name.split('_')[1]
                module = BaselineLightningModule(config, kind, stage='flow' if kind == 'latentfm' else kind)
                module.to(self.device)
                data = module.config.data
                if data.dataset == 'PENDULUM':
                    shape = (2, data.S, data.channel, data.p, data.p)
                elif data.dataset == 'MNIST':
                    shape = (2, data.channel, data.size, data.size)
                else:
                    shape = (2, data.size)
                x = torch.randn(shape, device=self.device, dtype=module.dtype)
                loss, _ = module.compute_loss(x)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(any(p.grad is not None for p in module.parameters()))
                generated = module.generate(2)
                self.assertEqual(tuple(generated.shape), shape)
                self.assertTrue(torch.isfinite(generated.flatten()).all())

    def test_rna_three_baselines(self):
        self.run_dataset('RNA')

    def test_pendulum_three_baselines(self):
        self.run_dataset('PENDULUM')


class ExtendedCPUTrainingTests(ExtendedTrainingChecks, unittest.TestCase):
    pass


@unittest.skipUnless(torch.backends.mps.is_available(), 'MPS unavailable')
class ExtendedMPSTrainingTests(ExtendedTrainingChecks, unittest.TestCase):
    device = 'mps'
