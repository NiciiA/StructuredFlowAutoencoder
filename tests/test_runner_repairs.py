"""Focused regressions for numerical endpoints and checkpoint-only retries."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'src_sfa')]
from models.structured_vae import MixtureSVAE
from evaluation_baselines import finite_metrics, evaluate_baseline
import run_experiments as runner


class RunnerRepairTests(unittest.TestCase):
    def test_gumbel_zero_endpoint_and_original_sampling(self):
        model = MixtureSVAE(2, 1, 3, [8])
        logits = torch.randn(8, 3, requires_grad=True)
        torch.manual_seed(8)
        expected = F.gumbel_softmax(logits, hard=True)
        torch.manual_seed(8)
        torch.testing.assert_close(model.draw_class(logits), expected, atol=0, rtol=0)
        with patch.object(torch.Tensor, 'exponential_', lambda value: value.zero_()):
            draw = model.draw_class(logits)
        (draw * torch.arange(3)).sum().backward()
        self.assertTrue(torch.isfinite(draw).all())
        self.assertTrue(torch.isfinite(logits.grad).all())
        torch.testing.assert_close(draw.sum(-1), torch.ones(8))

    def test_null_history_does_not_hide_bad_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'metrics/version_0').mkdir(parents=True)
            (root / 'metrics/version_0/metrics.csv').write_text('step,train_loss,val_loss\n1,2,3\n2,nan,nan\n')
            metrics = runner.training_curves(root, root / 'figures')
            self.assertIsNone(metrics['last_train_loss'])
            self.assertIsNone(metrics['last_validation_loss'])
            self.assertIn('warning', next(k for k in metrics if 'warning' in k))
            json.dumps(metrics, allow_nan=False)
        metrics = finite_metrics({'valid': 4., 'undefined': float('nan')})
        self.assertEqual(metrics['valid'], 4.)
        self.assertIsNone(metrics['undefined'])
        from test_baselines import small_config
        from utils import dict2namespace
        module = NS(config=dict2namespace(small_config()), device='cpu', dtype=torch.float32,
                    encode=lambda x: None, reconstruct=lambda x: None,
                    generate=lambda n: torch.full((n, 2), float('nan')))
        with self.assertRaisesRegex(ValueError, 'non-finite model outputs'):
            evaluate_baseline(module, torch.ones(8, 2), torch.arange(8), n_gen=8)

    def test_completed_training_reused_after_evaluation_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            args = NS(output=Path(directory), force=False, smoke=False, split='test', data_root=Path('data'),
                      pendulum_test_root=None, eval_samples=None)
            job = runner.experiment_matrix()[0]
            config = runner.prepare_config(job, 123, args)
            run = runner.run_directory(job, 123, args)
            old = run / 'attempt_001'
            log = old / 'exp/logs/pinwheel_vae'
            log.mkdir(parents=True)
            checkpoint = log / 'best.ckpt'
            checkpoint.write_bytes(b'original checkpoint')
            progress = {'vae': dict(epochs_completed=500, stop_reason='max_epochs', optimizer_steps_completed=98000)}
            (log / 'summary.json').write_text(json.dumps(dict(checkpoint=str(checkpoint), training_seconds=123., parameters=8, phase_progress=progress)))
            previous = dict(config=config, device='cpu', smoke_test=False, seed=123, dataset='pinwheel', model='vae',
                            estimator=None, attempt=str(old), checkpoint=str(checkpoint), status='failed', stage='evaluation',
                            dataset_audit={'sources': {}}, code_hash='previous code')
            runner.write_json(run / 'metrics.json', previous)
            def evaluate_only(command, path, env):
                self.assertTrue(command[1].endswith('compare.py'), 'Training must not be restarted')
                (Path(path).parent / 'evaluation.json').write_text('[{"sliced_wasserstein": 2.0}]')
            with patch.object(runner, 'run_command', side_effect=evaluate_only) as command:
                self.assertEqual(runner.run_job(job, 123, args, torch.device('cpu'), 'fixed code'), 'completed')
                self.assertEqual(command.call_count, 1)
            current = json.loads((run / 'metrics.json').read_text())
            self.assertEqual(current['checkpoint'], str(checkpoint))
            self.assertEqual(checkpoint.read_bytes(), b'original checkpoint')
            self.assertEqual(current['training_reused_from'], str(log))
            with patch.object(runner, 'run_command') as command:
                self.assertEqual(runner.run_job(job, 123, args, torch.device('cpu'), 'another reporting fix'), 'skipped')
                command.assert_not_called()

    def test_reports_written_after_each_job(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            counts = []
            def report(root):
                counts.append(len(json.loads((Path(root) / 'last_invocation.json').read_text())['jobs']))
            with patch.object(runner, 'experiment_matrix', return_value=runner.experiment_matrix()[:2]), \
                 patch.object(runner, 'run_job', side_effect=['completed', 'failed']), \
                 patch('make_report.make_report', side_effect=report):
                self.assertEqual(runner.main(['--smoke', '--device', 'cpu', '--output', directory]), 1)
            self.assertEqual(counts, [1, 2])


if __name__ == '__main__':
    unittest.main()
