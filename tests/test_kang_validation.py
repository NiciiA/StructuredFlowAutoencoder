"""Kang label validation preserves the eight-label source and split_B holdout."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src_sfa'), str(ROOT / 'scripts')]
from dataloader.dataloader_baselines import KANG_CELL_TYPES, rna_datasets, validate_kang_cell_types
from experiment_audit import dataset_details
from utils import dict2namespace
from baseline_fixtures import make_rna, extended_config


class KangValidationTests(unittest.TestCase):
    def test_existing_synthetic_smoke_labels_are_inferred_only_in_fixture_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            make_rna(Path(directory) / 'rna')
            config = extended_config('RNA', directory)
            config['data']['n_classes'] = 8
            config['experiment_protocol'] = dict(synthetic_fixture=True)
            config = dict2namespace(config)
            rna_datasets(config)
            self.assertEqual(config.data.n_classes, 3)
            config.experiment_protocol.synthetic_fixture = False
            with self.assertRaisesRegex(ValueError, 'cell types differ'):
                config.data.n_classes = 8
                rna_datasets(config)

    def test_eight_types_source_values_and_holdout_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            labels = ['CD14 Mono', 'CD4 T', 'B', 'CD16 Mono', 'CD8 T', 'T', 'NK', 'DC']
            obs = pd.DataFrame({'cell_type': labels * 2 + ['B'] * 4,
                                'split_B': ['train'] * 8 + ['valid'] * 8 + ['ood'] * 4,
                                'condition': ['ctrl'] * 8 + ['stimulated'] * 12},
                               index=[f'fixture-{i}' for i in range(20)])
            values = np.random.default_rng(1).random((20, 5000), dtype=np.float32)
            source = ad.AnnData(values.copy(), obs=obs)
            path = Path(directory) / 'kang_normalized_hvg.h5ad'
            source.write_h5ad(path)
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            data = dict(dataset='RNA', root=directory, size=5000, n_classes=8,
                        label_key='cell_type', split_key='split_B', train_split='train',
                        val_split='valid', test_split='ood', logit_transform=False)
            config = dict2namespace(dict(data=data))
            datasets = rna_datasets(config)
            for split in ['train', 'validation']:
                self.assertEqual({config.data.cell_types[int(y)] for _, y in datasets[split]}, KANG_CELL_TYPES)
            self.assertEqual({config.data.cell_types[int(y)] for _, y in datasets['test']}, {'B'})
            np.testing.assert_array_equal(datasets['train'].dataset.features.numpy(), values)
            self.assertEqual(datasets['validation'].indices, list(range(8, 16)))
            facts = dataset_details(json.dumps(data, sort_keys=True), False)
            self.assertEqual(facts['blockers'], [])
            self.assertEqual((facts['train_samples'], facts['validation_samples'], facts['test_samples']), (8, 8, 4))
            self.assertEqual(set(facts['cell_type_counts']), KANG_CELL_TYPES)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_missing_or_unknown_classes_are_not_silently_accepted(self):
        labels = sorted(KANG_CELL_TYPES)
        obs = pd.DataFrame({'cell_type': labels * 2, 'split_B': ['train'] * 8 + ['valid'] * 8})
        incomplete = obs.drop(obs[(obs.cell_type == 'T') & (obs.split_B == 'valid')].index)
        with self.assertRaisesRegex(ValueError, 'validation.*T'):
            validate_kang_cell_types(incomplete, 'cell_type', 'split_B', 'train', 'valid')
        unexpected = obs.copy()
        unexpected.loc[unexpected.cell_type == 'T', 'cell_type'] = 'unrecognized'
        with self.assertRaisesRegex(ValueError, 'unexpected.*unrecognized'):
            validate_kang_cell_types(unexpected, 'cell_type', 'split_B', 'train', 'valid')


if __name__ == '__main__':
    unittest.main()
