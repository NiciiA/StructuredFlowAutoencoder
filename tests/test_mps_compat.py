"""Run with: python -m unittest discover -s tests -v (MPS tests auto-skip)."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src_sfa'))
sys.path.insert(0, str(ROOT))
from compat import floating_dtype, trainer_device_kwargs, prepare_models, odeint_adjoint, DeviceLightningModule
from runner_mixture import FlowMatchingLightningModule, PinWheelMixtureLightningModule, MNISTMixtureRunner
from sfa_discrete import GaussianMixtureComponent, GaussianMixturePrior, CatNF_fixed, GumbelSoftmax
from sfa_llk import LLK
from sfa import GaussianPrior, CNF, FlowMatchingLoss
from sfa_lds import LatentDynamicalSystem, fullGauss, sGRU, FlowMatchingLossSeq
from models.nn import to_one_hot
from PIL import Image
from dataloader.dataloader_mnist import transform as mnist_transform
from dataloader.dataloader_cifar import transform as cifar_transform
from utils import dict2namespace
import yaml


def mixture_module(dtype, image=True):
    config = NS(flow=NS(pi_dim=3, k_dim=3, z_dim=2, beta=1.),
                data=NS(channel=1, size=2, samplesize=8), model=NS(ngf=8, cnn=image),
                training=NS(alpha=.01, clipval=1., n_epochs=20, batch_size=8, snapshot_freq=10),
                optim=NS(lr=.001, weight_decay=.0001, multiplier=.4))
    features = 4 if image else 2
    vt = LLK(2, 2, model='mlp', is_image=image, in_ch=1,
             hidden_dim=features, hidden_features=[8], freqs=2)
    rt = GaussianMixtureComponent(3, 2, features, hidden_dim=3, hidden_features=[8])
    Rt = CatNF_fixed(features, 3, hidden_features=[8])
    priorz = GaussianMixturePrior(3, 2, hidden_features=[])
    if image:
        module = FlowMatchingLightningModule(vt, Rt, rt, priorz, None, config, NS())
    else:
        module = PinWheelMixtureLightningModule(vt, Rt, rt, priorz, config, NS())
    return module.to(dtype=dtype)


class DeviceSelectionTests(unittest.TestCase):
    def test_image_preprocessing_precision(self):
        pixels = np.arange(16, dtype=np.uint8).reshape(4, 4)
        image = Image.fromarray(pixels)
        original_dtype = torch.get_default_dtype()
        expected = torch.from_numpy(pixels).to(torch.float64).unsqueeze(0) / 255
        expected = torch.logit(.01 + .98 * expected)
        torch.testing.assert_close(mnist_transform(image), expected, rtol=0, atol=0)
        self.assertEqual(cifar_transform(image).dtype, torch.float64)
        self.assertEqual(torch.get_default_dtype(), original_dtype)

    def test_mnist_config_posterior_dimensions(self):
        with (ROOT / 'configs/mnist.yml').open() as handle:
            config = dict2namespace(yaml.safe_load(handle))
        config.device = torch.device('cpu')
        config.model.cnn = True
        with tempfile.TemporaryDirectory() as directory, patch('runner_mixture.pl.Trainer'):
            runner = MNISTMixtureRunner(NS(log_path=directory), config)
            expected = config.data.channel * config.data.size ** 2 + config.flow.pi_dim + 2 * config.flow.freqs
            first_linear = next(layer for layer in runner.rt.hyper.modules() if isinstance(layer, torch.nn.Linear))
            self.assertEqual(first_linear.in_features, expected)
            self.assertEqual(first_linear.weight.dtype, torch.float64)

    def test_selection_and_precision(self):
        with patch('torch.cuda.is_available', return_value=True):
            kwargs = trainer_device_kwargs()
            self.assertEqual(kwargs['accelerator'], 'gpu')
            self.assertIsInstance(kwargs['strategy'], pl.strategies.DDPStrategy)
            self.assertTrue(kwargs['strategy']._ddp_kwargs['find_unused_parameters'])
        with patch('torch.cuda.is_available', return_value=False):
            with patch('torch.backends.mps.is_available', return_value=True):
                self.assertEqual(trainer_device_kwargs(), dict(accelerator='mps', devices=1,
                                  strategy='auto', precision='32-true'))
            with patch('torch.backends.mps.is_available', return_value=False):
                self.assertEqual(trainer_device_kwargs()['accelerator'], 'cpu')
        self.assertEqual(floating_dtype('mps'), torch.float32)
        self.assertEqual(floating_dtype('cpu'), torch.float64)
        self.assertEqual(floating_dtype('cuda'), torch.float64)
        runner = NS(config=NS(device=torch.device('cpu')), vt=torch.nn.Linear(2, 2))
        prepare_models(runner)
        self.assertEqual(runner.vt.weight.dtype, torch.float64)

    def test_imports_do_not_change_default_dtype(self):
        # Fresh imports matter: cached modules would hide import-time side effects.
        code = '''import sys, torch
sys.path.insert(0, 'src_sfa')
for name in ['models.unet', 'dataloader.dataloader_mnist', 'dataloader.dataloader_cifar',
             'runner_mixture', 'runner_pendulum']:
    before = torch.get_default_dtype()
    __import__(name)
    assert torch.get_default_dtype() == before, name
'''
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)


class ComputationChecks:
    device = 'cpu'
    dtypes = (torch.float32, torch.float64)

    def test_setup_before_lightning_device_transfer(self):
        # setup runs while parameters can still be doubles on the CPU.
        module = DeviceLightningModule()
        module.model = torch.nn.Linear(2, 2, dtype=torch.float64)
        module.priorz = torch.distributions.Normal(torch.zeros(2, dtype=torch.float64),
                                                 torch.ones(2, dtype=torch.float64))
        module._trainer = NS(strategy=NS(root_device=torch.device(self.device)))
        module.setup('fit')
        module._trainer = None
        dtype = floating_dtype(self.device)
        self.assertEqual(module.dtype, dtype)
        self.assertEqual(module.priorz.loc.dtype, dtype)
        self.assertEqual(module.priorz.loc.device.type, self.device)
        self.assertEqual(module.standard_normal(2).loc.dtype, dtype)

    def test_distribution_and_batch_placement(self):
        for dtype in self.dtypes:
            for image in (False, True):
                with self.subTest(dtype=dtype, image=image):
                    module = mixture_module(dtype, image).to(self.device)
                    module.setup('fit')
                    x = torch.from_numpy(np.ones((8, 1, 2, 2) if image else (8, 2)))
                    labels = torch.arange(8, dtype=torch.long) % 3
                    mask = labels > 0
                    batch = module.transfer_batch_to_device((x, labels, mask), torch.device(self.device), 0)
                    self.assertEqual(batch[0].dtype, dtype)
                    self.assertEqual(batch[1].dtype, torch.long)
                    self.assertEqual(batch[2].dtype, torch.bool)
                    for value in batch:
                        self.assertEqual(value.device.type, self.device)
                    prior = module.priorpi
                    self.assertEqual(prior.loc.dtype, dtype)
                    self.assertEqual(prior.loc.device.type, self.device)
                    logits = prior.rsample((8,))
                    dist = module.priorz(logits)
                    self.assertEqual(dist.rsample().dtype, dtype)
                    self.assertTrue(torch.isfinite(dist.log_prob(dist.rsample())).all())
                    one_hot = to_one_hot(batch[1], 3)
                    self.assertEqual(one_hot.device.type, self.device)
                    self.assertEqual(GumbelSoftmax(3).sample(logits).dtype, dtype)
                    loss = module.flow_matching_loss(batch[0])
                    self.assertEqual(loss.dtype, dtype)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for model in (module.vt, module.rt, module.Rt):
                        self.assertTrue(any(p.grad is not None for p in model.parameters()))
                        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_minimal_lightning_training(self):
        for dtype in self.dtypes:
            module = mixture_module(dtype)
            before = next(module.vt.parameters()).detach().clone()
            # Double precision host batches exercise conversion before MPS transfer.
            data = TensorDataset(torch.randn(8, 1, 2, 2, dtype=torch.float64), torch.arange(8))
            trainer = pl.Trainer(accelerator=self.device, devices=1, strategy='auto', precision='32-true',
                                 max_steps=1, max_epochs=1, limit_val_batches=0,
                                 logger=False, enable_checkpointing=False,
                                 enable_model_summary=False, enable_progress_bar=False)
            trainer.fit(module, DataLoader(data, batch_size=8))
            self.assertEqual(trainer.global_step, 1)
            self.assertEqual(module.dtype, dtype)
            self.assertTrue(torch.isfinite(trainer.callback_metrics['train_loss']))
            self.assertFalse(torch.equal(before, next(module.vt.parameters()).detach().cpu()))

    def test_continuous_loss_and_ode(self):
        for dtype in self.dtypes:
            x = torch.randn(4, 2, device=self.device, dtype=dtype)
            vt = LLK(2, 2, model='mlp', hidden_dim=2, hidden_features=[8], freqs=2).to(device=self.device, dtype=dtype)
            rt = GaussianPrior(2, 2, hidden_features=[8]).to(device=self.device, dtype=dtype)
            prior = torch.distributions.Normal(x.new_zeros(2), x.new_ones(2))
            loss = FlowMatchingLoss(vt, rt, prior, fixz=True)(x)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            z = rt.rsample(x)
            with torch.no_grad():
                decoded = vt.decode(x, z)
                log_prob = vt.log_prob(x, z)
            self.assertEqual(decoded.dtype, dtype)
            self.assertEqual(decoded.device.type, self.device)
            self.assertTrue(torch.isfinite(log_prob).all())
            # Exercise the adjoint solver during backward, too.
            vt.decode(x, z).square().mean().backward()

    def test_ode_gradient(self):
        for dtype in self.dtypes:
            class Exponential(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.rate = torch.nn.Parameter(torch.tensor(.2, device=self_device, dtype=dtype))
                def forward(self, t, y):
                    return self.rate * y
            self_device = self.device
            func = Exponential()
            initial = torch.ones(2, device=self.device, dtype=dtype, requires_grad=True)
            result = odeint_adjoint(func, initial, initial.new_tensor([0., 1.]), atol=1e-6, rtol=1e-6)[-1]
            result.sum().backward()
            expected = torch.exp(initial.new_tensor(.2))
            torch.testing.assert_close(result, expected.expand_as(result), rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(initial.grad, expected.expand_as(initial), rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(func.rate.grad, 2 * expected, rtol=2e-5, atol=2e-5)

    def test_sequence_prior_and_recurrent_state(self):
        for dtype in self.dtypes:
            prior = LatentDynamicalSystem(2).to(device=self.device, dtype=dtype)
            z = prior.rsample(4, 3, device=self.device)
            self.assertEqual(z.dtype, dtype)
            self.assertEqual(z.device.type, self.device)
            self.assertTrue(torch.isfinite(prior._log_prob(z[0], None)).all())
            gru = sGRU(2, 4, 1, 3, 1).to(device=self.device, dtype=dtype)
            output, _ = gru(z)
            self.assertEqual(output.dtype, dtype)
            rt = fullGauss(2, 2, S=3, F=1, num_hidden=4, num_layers=1,
                           hidden_features=[8]).to(device=self.device, dtype=dtype)
            vt = LLK(2, 2, model='mlp', hidden_dim=2, hidden_features=[8], freqs=2).to(device=self.device, dtype=dtype)
            x = torch.randn(3, 4, 2, device=self.device, dtype=dtype)
            loss = FlowMatchingLossSeq(vt, rt, prior, const=True)(x)
            self.assertEqual(loss.dtype, dtype)
            self.assertTrue(torch.isfinite(loss).all())
            loss.backward()
            probabilities = rt.log_prob_sequence(z, x, t=x.new_tensor(.5))
            self.assertTrue(torch.isfinite(probabilities).all())


class CPUComputationTests(ComputationChecks, unittest.TestCase):
    pass


@unittest.skipUnless(torch.backends.mps.is_available(), 'MPS is unavailable')
class MPSComputationTests(ComputationChecks, unittest.TestCase):
    device = 'mps'
    dtypes = (torch.float32,)


if __name__ == '__main__':
    unittest.main()
