"""Focused baseline regressions; GPU tests run when the device is available."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src_sfa'))
from models.baselines import VAE, FlowMatching
from runner_baselines import BaselineLightningModule
from evaluation_baselines import evaluation_seed, evaluate_baseline, evaluation_data, save_samples, TrainingTimer
from compare import compare
from main import _get_runner_cls


def small_config(dataset='PinWheel', device='cpu'):
    image = dataset == 'MNIST'
    return dict(seed=123, device=device,
                data=dict(dataset=dataset, size=28 if image else 2, channel=1,
                          n_classes=10 if image else 5, samplesize=8, test_samplesize=4,
                          num_workers=0, logit_transform=True),
                model=dict(latent_dim=3 if image else 1, hidden_features=[8], flow_hidden_features=[8]),
                training=dict(batch_size=16, n_epochs=1, ae_epochs=1, flow_epochs=1, snapshot_freq=1),
                optim=dict(lr=.001, weight_decay=.0001),
                sample=dict(n_gen=8, steps=4), evaluation=dict(n_samples=32, projections=8))


class BaselineModelTests(unittest.TestCase):
    def test_vae_kl_and_gaussian_reconstruction(self):
        model = VAE(2, 1, [])
        for parameter in model.parameters():
            parameter.data.zero_()
        x = torch.ones(4, 2)
        loss, reconstruction, kl = model.loss(x)
        self.assertEqual(kl.item(), 0.)
        expected = .5 * (x.square() + np.log(2 * np.pi)).sum(-1).mean()
        torch.testing.assert_close(reconstruction, expected)
        torch.testing.assert_close(loss, reconstruction + kl)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_flow_objective_and_midpoint_sampler(self):
        model = FlowMatching(2, [])
        for parameter in model.parameters():
            parameter.data.zero_()
        with evaluation_seed(123):
            expected = torch.randn(5, 2)
        with evaluation_seed(123):
            torch.testing.assert_close(model.sample(5, steps=4), expected)
        with evaluation_seed(123):
            noise = torch.randn(5, 2)
        with evaluation_seed(123):
            torch.testing.assert_close(model.loss(torch.ones(5, 2)), (1 - noise).square().mean())
        with self.assertRaises(ValueError):
            model.sample(5, steps=0)

    def test_rng_restoration_and_shared_evaluation_data(self):
        np.random.seed(10)
        torch.manual_seed(10)
        numpy_state, torch_state = np.random.get_state(), torch.get_rng_state()
        from utils import dict2namespace
        config = dict2namespace(small_config())
        x1, y1 = evaluation_data(config, 123, 20)
        x2, y2 = evaluation_data(config, 123, 20)
        torch.testing.assert_close(x1, x2)
        torch.testing.assert_close(y1, y2)
        self.assertTrue(np.array_equal(np.random.get_state()[1], numpy_state[1]))
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))

    def test_runners_and_matched_configs(self):
        for dataset, sfa_name in [('pinwheel', 'pinwheel_discrete.yml'), ('mnist', 'mnist.yml')]:
            with (ROOT / 'configs' / sfa_name).open() as handle:
                sfa = yaml.safe_load(handle)
            for kind in ['vae', 'latentfm', 'fm']:
                self.assertEqual(_get_runner_cls(dataset + '_' + kind).kind, kind)
                with (ROOT / 'configs' / f'{dataset}_{kind}.yml').open() as handle:
                    config = yaml.safe_load(handle)
                for key in ['dataset', 'n_classes', 'samplesize', 'test_samplesize', 'size', 'logit_transform']:
                    self.assertEqual(config['data'][key], sfa['data'][key])


class TrainingChecks:
    device = 'cpu'

    def test_train_sample_checkpoint_and_frozen_autoencoder(self):
        for dataset in ['PinWheel', 'MNIST']:
            for kind in ['vae', 'latentfm', 'fm']:
                with self.subTest(dataset=dataset, kind=kind), tempfile.TemporaryDirectory() as directory:
                    config = small_config(dataset, self.device)
                    shape = (16, 1, 28, 28) if dataset == 'MNIST' else (16, 2)
                    data = TensorDataset(torch.randn(shape, dtype=torch.float64), torch.arange(16) % config['data']['n_classes'])
                    loader = DataLoader(data, batch_size=16)
                    stage = 'autoencoder' if kind == 'latentfm' else kind
                    module = BaselineLightningModule(config, kind, stage)
                    before = [p.detach().clone() for p in module.parameters() if p.requires_grad]
                    timer = TrainingTimer()
                    trainer = pl.Trainer(accelerator=self.device, devices=1, max_epochs=1,
                                         limit_train_batches=1, limit_val_batches=1, num_sanity_val_steps=0,
                                         logger=False, enable_checkpointing=False, enable_progress_bar=False,
                                         enable_model_summary=False, default_root_dir=directory, callbacks=[timer])
                    trainer.fit(module, loader, loader)
                    self.assertEqual(trainer.global_step, 1)
                    self.assertGreater(timer.seconds, 0)
                    self.assertTrue(torch.isfinite(trainer.callback_metrics['val_loss']))
                    self.assertTrue(any(not torch.equal(old, new.detach()) for old, new in
                                        zip(before, [p for p in module.parameters() if p.requires_grad])))
                    if kind == 'latentfm':
                        frozen = {key: value.detach().clone() for key, value in module.model.autoencoder.state_dict().items()}
                        module.stage = module.hparams.stage = 'flow'
                        module.model.autoencoder.requires_grad_(False)
                        module.model.flow.requires_grad_(True)
                        flow_trainer = pl.Trainer(accelerator=self.device, devices=1, max_epochs=1,
                                                  limit_train_batches=1, limit_val_batches=1, num_sanity_val_steps=0,
                                                  logger=False, enable_checkpointing=False, enable_progress_bar=False,
                                                  enable_model_summary=False, default_root_dir=directory)
                        flow_trainer.fit(module, loader, loader)
                        for key, value in module.model.autoencoder.state_dict().items():
                            torch.testing.assert_close(value, frozen[key], rtol=0, atol=0)
                        trainer = flow_trainer
                    checkpoint = str(Path(directory) / 'model.ckpt')
                    trainer.save_checkpoint(checkpoint)
                    restored = BaselineLightningModule.load_from_checkpoint(checkpoint, map_location='cpu')
                    restored.eval()
                    for old, new in zip(module.parameters(), restored.parameters()):
                        torch.testing.assert_close(old, new, rtol=0, atol=0)
                    if kind == 'latentfm':
                        self.assertEqual(restored.stage, 'flow')
                        self.assertFalse(any(p.requires_grad for p in restored.model.autoencoder.parameters()))
                    dtype = torch.float32 if self.device == 'mps' else torch.float64
                    restored.to(device=self.device, dtype=dtype)
                    self.assertTrue(all(p.device.type == self.device and p.dtype == dtype for p in restored.parameters()))
                    with evaluation_seed(123):
                        generated = restored.generate(8)
                    with evaluation_seed(123):
                        torch.testing.assert_close(restored.generate(8), generated, rtol=0, atol=0)
                    self.assertEqual(tuple(generated.shape), (8,) + shape[1:])
                    self.assertTrue(torch.isfinite(generated).all())
                    metrics, samples = evaluate_baseline(restored, data.tensors[0], data.tensors[1], n_gen=8, projections=8)
                    self.assertTrue(np.isfinite(metrics['sliced_wasserstein']))
                    if kind == 'fm':
                        self.assertIsNone(metrics['reconstruction_mse'])
                        self.assertIsNone(metrics['latent_nmi'])
                    else:
                        self.assertTrue(np.isfinite(metrics['reconstruction_mse']))
                    save_samples(samples, restored.config, Path(directory) / 'samples.png')
                    self.assertTrue((Path(directory) / 'samples.png').is_file())
                    if dataset == 'PinWheel' and kind == 'vae':
                        output = Path(directory) / 'comparison.csv'
                        rows = compare([checkpoint, checkpoint], output, max_samples=20, n_gen=8, projections=8)
                        self.assertEqual(rows[0]['evaluation_fingerprint'], rows[1]['evaluation_fingerprint'])
                        self.assertEqual(rows[0]['sliced_wasserstein'], rows[1]['sliced_wasserstein'])
                        self.assertTrue(output.is_file())


class CPUTrainingTests(TrainingChecks, unittest.TestCase):
    pass


@unittest.skipUnless(torch.backends.mps.is_available(), 'MPS is unavailable')
class MPSTrainingTests(TrainingChecks, unittest.TestCase):
    device = 'mps'


if __name__ == '__main__':
    unittest.main()
