"""Small protocol, pairing and crash-recovery checks. No full model training."""

# ruff: noqa: E402
import copy
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src_sfa")]

from rna_study.cli import jobs
from rna_study.data import CONFIG, config, groups, sha
from rna_study.fit import fit_stage, learning_rate, read_weights
from rna_study.metrics import annotation_options, clustering, paired, vendi


class ProtocolTests(unittest.TestCase):
    def test_config_untouched(self):
        before = sha(CONFIG)
        smoke, full = config(True), config(False)
        self.assertEqual(full["seeds"], [0, 1, 2])
        self.assertEqual(len(set(jobs(full))), 9)
        self.assertEqual(full["epochs"], {"sfa": 200, "autoencoder": 50, "flow": 150, "vae": 200})
        self.assertEqual((full["batch"], full["latent_dim"], full["width"]), (256, 32, 800))
        self.assertEqual(set(smoke["epochs"].values()), {1})
        self.assertEqual(learning_rate(full, "sfa", 1), 1e-5)
        self.assertAlmostEqual(learning_rate(full, "sfa", 6), 0.001)
        self.assertLess(learning_rate(full, "sfa", 200), 1e-5)
        self.assertEqual(sha(CONFIG), before)

    def test_only_vae_changes_rate_after_epoch_60(self):
        c = config()
        for epoch in (1, 60, 61, 200):
            self.assertEqual(learning_rate(c, "vae", epoch), 0.001 if epoch <= 60 else 0.0003)
        for stage in ("autoencoder", "flow"):
            for epoch in range(1, c["epochs"][stage] + 1):
                self.assertEqual(learning_rate(c, stage, epoch), 0.001)

    def test_no_final_cells_in_smoke(self):
        import anndata

        path = ROOT / config()["file"]
        if not path.is_file():
            self.skipTest("Requires local CPA metadata")
        data = anndata.read_h5ad(path, backed="r")
        try:
            a = groups(data.obs, config())
            b = groups(data.obs, config(True))
            self.assertEqual([len(x) for x in a.values()], [11576, 726, 500, 774])
            self.assertFalse(
                set(np.concatenate(list(b.values()))) & set(np.r_[a["test"], a["ood"]])
            )
            ids = data.obs.iloc[a["test"]]
            self.assertEqual(ids.seurat_annotations.nunique(), 10)
            self.assertEqual((ids.cell_type == "T").sum(), 31)
            self.assertEqual(set(data.obs.iloc[a["ood"]].condition), {"stimulated"})
            self.assertEqual(set(ids.loc[ids.cell_type == "B", "condition"]), {"ctrl"})
        finally:
            data.file.close()

    def test_single_class_ood_rejected(self):
        with self.assertRaises(ValueError):
            clustering(np.eye(8), np.array(["B"] * 8), 7, 42)

    def test_annotations_are_counterfactual(self):
        y = np.array(["T", "CD8 T", "CD4 T", "B"])
        original = y.copy()
        variants = list(annotation_options(y, y))
        self.assertEqual([x[-1] for x in variants], [8, 10, 7, 7, 7])
        self.assertEqual(variants[2][1].sum(), 3)
        self.assertEqual(variants[3][2][0], "CD4 T")
        self.assertEqual(variants[4][2][0], "CD8 T")
        np.testing.assert_array_equal(y, original)

    def test_paired_model_differences(self):
        frame = pd.DataFrame(
            dict(
                model=["sfa", "sfa", "latentfm", "latentfm"],
                seed=[0, 1, 1, 0],
                nmi=[0.6, 0.5, 0.5, 0.4],
                ari=[0.7, 0.3, 0.2, 0.1],
            )
        )
        diff = paired(frame, ["seed"]).set_index("seed")
        self.assertAlmostEqual(diff.loc[0, "delta_nmi"], 0.2)
        self.assertAlmostEqual(diff.loc[1, "delta_ari"], 0.1)
        with self.assertRaises(ValueError):
            paired(frame.iloc[:-1], ["seed"])

    def test_vendi_endpoints(self):
        self.assertAlmostEqual(vendi(np.eye(10)), 10.0)
        self.assertAlmostEqual(vendi(np.ones((10, 20))), 1.0)


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(3, 1).double()

    def forward(self, x):
        return (self.net(x) - torch.randn(len(x), 1, dtype=x.dtype)).square().mean()

    def loss(self, x):
        return (self(x),)


class ResumeTests(unittest.TestCase):
    def test_interrupted_matches_continuous(self):
        for stage in ("sfa", "vae"):
            with self.subTest(stage=stage):
                self.check_resume(stage)

    def check_resume(self, stage):
        c = config(True)
        c["batch"] = 4
        c["epochs"][stage] = 3
        c["vae_lr_after_epoch"] = 1
        d = SimpleNamespace(
            x=np.arange(36).reshape(12, 3) / 40, train=np.arange(8), g={"val": np.arange(8, 12)}
        )
        a = TinyNet()
        b = copy.deepcopy(a)
        flag = [False]

        @contextmanager
        def fake_stop():
            yield flag

        def request(*args):
            flag[0] = True

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            good = fit_stage(a, stage, 2, d, c, root / "a", "sig", lambda *args: None)
            with (
                patch("rna_study.fit.finish_epoch", fake_stop),
                self.assertRaises(KeyboardInterrupt),
            ):
                fit_stage(b, stage, 2, d, c, root / "b", "sig", request)
            path = root / "b/resume.pt"
            self.assertTrue(path.is_file())
            with self.assertRaises(ValueError):
                read_weights(path, "wrong")
            self.assertEqual(len(read_weights(path, "sig")["history"]), 1)
            result = fit_stage(TinyNet(), stage, 2, d, c, root / "b", "sig", lambda *args: None)
            self.assertEqual(result["best_val"], good["best_val"])
            self.assertEqual(result["steps"], 6)
            self.assertFalse(path.exists())
            full = read_weights(root / "a/best.pt", "sig")
            resumed = read_weights(root / "b/best.pt", "sig")
            if stage == "vae":
                self.assertEqual([r["lr"] for r in resumed["history"]], [0.001, 0.0003, 0.0003])
            for k, v in full["net"].items():
                self.assertTrue(torch.equal(v, resumed["net"][k]))
            self.assertEqual(
                [r["train_loss"] for r in full["history"]],
                [r["train_loss"] for r in resumed["history"]],
            )


if __name__ == "__main__":
    unittest.main()
