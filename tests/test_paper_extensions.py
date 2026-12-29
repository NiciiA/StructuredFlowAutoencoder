"""Small numerical regressions for paper models, trajectory sampling and metrics."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src_sfa'), str(ROOT / 'scripts')]
from models.baselines import VampVAE
from paper_evaluation import soft_nmi_eq16, exact_w1_batches, emnist_ood, evaluate_paper
from runner_baselines import BaselineLightningModule
from scfm import compare_estimators, matching_loss
from sfa_lds import fullGauss, FlowMatchingLossSeq, LatentDynamicalSystem
from test_baselines import small_config
from baseline_fixtures import extended_config


class PaperExtensionTests(unittest.TestCase):
    def test_vamp_prior_and_joint_vae_flow_gradients(self):
        model = VampVAE(2, 1, [8], components=3)
        x = torch.randn(6, 2)
        q = model.posterior(model.pseudo_inputs)
        z = torch.randn(6, 1)
        expected = torch.stack([torch.distributions.Normal(q.loc[k], q.scale[k]).log_prob(z).sum(-1)
                                for k in range(3)], -1).logsumexp(-1) - np.log(3)
        torch.testing.assert_close(model.prior_log_prob(z), expected)
        model.loss(x)[0].backward()
        self.assertTrue(torch.isfinite(model.pseudo_inputs.grad).all())
        self.assertGreater(model.pseudo_inputs.grad.abs().sum().item(), 0)
        config = small_config()
        config['model'].update(activation='tanh', flow_weight=1.)
        module = BaselineLightningModule(config, 'latentfm_vae', 'flow')
        module.compute_loss(x.double())[0].backward()
        for network in [module.model.vae.encoder, module.model.vae.decoder, module.model.flow]:
            self.assertGreater(sum(p.grad.abs().sum().item() for p in network.parameters()), 0)

    def test_autoregressive_samples_and_batch_independence(self):
        torch.manual_seed(3)
        posterior = fullGauss(2, 2, S=4, F=1, num_hidden=4, num_layers=2,
                              hidden_features=[8], freqs=1, dsemb=2)
        # The initial zero final layer would mask accidental cross-batch mixing.
        for layer in posterior.fc.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=.1)
        x = torch.randn(4, 3, 2)
        with patch.object(posterior.rnnz, 'recurse', wraps=posterior.rnnz.recurse) as recurse:
            sampled = posterior.decode_sampled_history(x)
        for s, call in enumerate(recurse.call_args_list):
            torch.testing.assert_close(call.args[0], sampled[s])
        original = posterior.decode_sampled_history(x, deterministic=True)
        order = torch.tensor([2, 0, 1])
        permuted = posterior.decode_sampled_history(x[:, order], deterministic=True)
        torch.testing.assert_close(permuted, original[:, order])
        sampled.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in posterior.parameters() if p.grad is not None))

    def test_sequential_time_sum_and_same_parameter_probe(self):
        class Velocity(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(.3))
            def forward(self, t, x, z):
                return self.weight * z

        class Posterior(nn.Module):
            def __init__(self):
                super().__init__()
                self.mean = nn.Parameter(torch.tensor(.4))
                self.draws = []
            def decode_sequence(self, prior, x, **kwargs):
                z = self.mean + torch.randn_like(prior)
                self.draws.append(z)
                return z

        posterior, velocity = Posterior(), Velocity()
        objective = FlowMatchingLossSeq(velocity, posterior, LatentDynamicalSystem(2),
                                         alpha=0., const=True, sample_history=True)
        x, source = torch.randn(4, 3, 2), torch.randn(4, 3, 2)
        for estimator, count in [('single', 1), ('mean4', 4), ('cross', 2)]:
            objective.estimator = estimator
            posterior.draws.clear()
            loss = objective(x, times=x.new_tensor([.5]), source=source)
            fields = [velocity.weight * z.sum(0) for z in posterior.draws]
            target = ((1 - objective.sig_min) * source - x).sum(0)
            torch.testing.assert_close(loss, matching_loss(fields, target, estimator) / len(x))
            self.assertEqual(len(fields), count)
            if count > 1:
                self.assertFalse(torch.equal(posterior.draws[0], posterior.draws[1]))
        module = nn.Module()
        module.flow_matching_loss = objective
        before = copy.deepcopy(module.state_dict())
        probe = compare_estimators(module, x, repeats=3)
        self.assertEqual(set(probe['estimators']), {'single', 'mean4', 'cross'})
        for name, value in module.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_literal_soft_nmi_transport_and_emnist_selection(self):
        labels = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(soft_nmi_eq16(np.eye(2)[labels], labels), .5)
        self.assertAlmostEqual(soft_nmi_eq16(np.full((4, 2), .5), labels), 0.)
        self.assertIsNone(soft_nmi_eq16(np.ones((4, 1)), np.zeros(4, dtype=int)))
        scores = exact_w1_batches(np.array([[0.], [2.]]), np.array([[1.], [3.]]), 2)
        self.assertAlmostEqual(scores['raw'], 1.)
        self.assertAlmostEqual(scores['author_scaled'], 1 / .3)
        class EMNISTFixture:
            classes = list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ')
            targets = torch.arange(26).repeat_interleave(60)
            def __init__(self, *args, **kwargs):
                self.kwargs = kwargs
                assert kwargs['split'] == 'balanced' and not kwargs['train']
            def __getitem__(self, i):
                return torch.zeros(1, 28, 28), self.targets[i]
        with patch('torchvision.datasets.EMNIST', EMNISTFixture):
            images, selected = emnist_ood(None, 1000, 123)
        self.assertEqual(images.shape, (1000, 1, 28, 28))
        torch.testing.assert_close(selected.bincount(), torch.full((20,), 50))

    def test_paper_evaluation_preserves_unconditional_pendulum_baselines(self):
        with tempfile.TemporaryDirectory() as directory:
            config = extended_config('PENDULUM', directory)
            config['model'].update(context_dim=8, position_dim=4, latent_dim=2)
            x, states = torch.randn(4, 4, 1, 4, 4, dtype=torch.float64), torch.randn(4, 4, 2)
            for kind in ['vae', 'fm', 'latentfm', 'gld_svae']:
                module = BaselineLightningModule(config, kind, 'flow' if kind == 'latentfm' else None).eval()
                destination = Path(directory) / kind
                row = evaluate_paper(module, x, states, destination, smoke=True)
                self.assertIsNone(row['metrics']['rmse_z_paper_angle_velocity'])
                if kind == 'fm':
                    self.assertIsNone(row['metrics']['rmse_x_pixel'])
                    with patch.object(module, 'generate', return_value=torch.full_like(x, float('inf'))):
                        with self.assertRaisesRegex(ValueError, 'before inverse transform'):
                            evaluate_paper(module, x, states, destination, smoke=True)
                else:
                    self.assertTrue(np.isfinite(row['metrics']['rmse_x_pixel']))
                self.assertTrue((destination / 'trajectory_comparison.png').exists())


if __name__ == '__main__':
    unittest.main()
