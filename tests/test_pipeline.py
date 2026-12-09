"""Unit and smoke test suite for models, fusion, statistics, and preprocessing."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from src.config import PROCESSED_DIR
from src.models import (
    CapsNetBlock,
    CapsNetMarginLoss,
    DecisionLateFusion,
    Model1IndoBERT,
    Model2IndoBERTTFIDF,
    Model3ProposedText,
    ModelV1ResNet,
    ModelV2ResNetCapsNet,
    squash,
)
from src.preprocessing import (
    SLANG_DICT,
    FastTextExpander,
    clean_text,
    normalize_slang,
    preprocess_text,
)
from src.trainer import TrainConfig, train_and_evaluate
from src.utils import (
    build_optimizer,
    compute_balanced_class_weights,
    compute_binary_metrics,
    run_mcnemar_test,
)


class TestCapsNetComponents(unittest.TestCase):
    """Verify mathematical properties of Capsule Network building blocks."""

    def test_squash_norm_bounded(self) -> None:
        x = torch.randn(10, 5, 16) * 100.0
        v = squash(x, dim=-1)
        norms = torch.norm(v, dim=-1)
        self.assertTrue((norms < 1.0).all())
        self.assertTrue((norms >= 0.0).all())

    def test_squash_zero_tensor_stability(self) -> None:
        v = squash(torch.zeros(4, 8), dim=-1)
        self.assertFalse(torch.isnan(v).any())
        self.assertEqual(v.sum().item(), 0.0)

    def test_squash_direction_preservation(self) -> None:
        x = torch.tensor([[3.0, 4.0]])
        v = squash(x, dim=-1)
        unit_x = x / torch.norm(x, dim=-1, keepdim=True)
        unit_v = v / torch.norm(v, dim=-1, keepdim=True)
        self.assertTrue(torch.allclose(unit_x, unit_v, atol=1e-5))

    def test_capsnet_block_output_shape(self) -> None:
        block = CapsNetBlock(in_features=512, num_primary_caps=8, primary_dim=16, num_digit_caps=10, digit_dim=16)
        out = block(torch.randn(4, 512))
        self.assertEqual(out.shape, (4, 160))
        self.assertEqual(block.num_primary_caps, 8)
        self.assertEqual(block.primary_dim, 16)
        self.assertEqual(block.num_routing, 3)

    def test_capsnet_block_return_capsules(self) -> None:
        block = CapsNetBlock(in_features=512)
        flat, caps, norms = block(torch.randn(4, 512), return_capsules=True)
        self.assertEqual(flat.shape, (4, 160))
        self.assertEqual(caps.shape, (4, 10, 16))
        self.assertEqual(norms.shape, (4, 10))

    def test_capsnet_margin_loss(self) -> None:
        loss_fn = CapsNetMarginLoss()
        norms = torch.tensor([[0.85, 0.15], [0.10, 0.90]])
        labels = torch.tensor([0, 1])
        loss = loss_fn(norms, labels)
        self.assertFalse(torch.isnan(loss))
        self.assertGreater(loss.item(), 0.0)


class TestModelArchitectures(unittest.TestCase):
    """Verify forward pass dimensions for text and visual architectures."""

    def setUp(self) -> None:
        self.batch_size = 4
        self.bert = torch.randn(self.batch_size, 768)
        self.tfidf = torch.randn(self.batch_size, 5000)
        self.fasttext = torch.randn(self.batch_size, 300)
        self.image = torch.randn(self.batch_size, 2048)

    def test_model1_indobert(self) -> None:
        self.assertEqual(Model1IndoBERT()(self.bert).shape, (self.batch_size, 2))

    def test_model2_indobert_tfidf(self) -> None:
        self.assertEqual(Model2IndoBERTTFIDF()(self.bert, self.tfidf).shape, (self.batch_size, 2))

    def test_model3_proposed_text(self) -> None:
        model = Model3ProposedText()
        self.assertEqual(model.concat_dim, 1132)
        out = model(self.bert, self.tfidf, self.fasttext)
        self.assertEqual(out.shape, (self.batch_size, 2))

    def test_model_v1_resnet(self) -> None:
        self.assertEqual(ModelV1ResNet()(self.image).shape, (self.batch_size, 2))

    def test_model_v2_resnet_capsnet(self) -> None:
        model = ModelV2ResNetCapsNet()
        self.assertEqual(model.capsnet.num_primary_caps, 8)
        self.assertEqual(model.capsnet.primary_dim, 16)
        self.assertEqual(model.capsnet.num_routing, 3)
        self.assertEqual(model(self.image).shape, (self.batch_size, 2))


class TestDecisionLateFusion(unittest.TestCase):
    """Verify weighted probability interpolation and missing-image fallback masking."""

    def test_missing_image_fallback(self) -> None:
        fusion = DecisionLateFusion(weight=0.80)
        p_text = np.array([0.80, 0.20, 0.90])
        p_image = np.array([0.10, 0.99, 0.05])
        mask = np.array([False, False, False])
        np.testing.assert_allclose(fusion.predict_proba(p_text, p_image, mask), p_text)

    def test_weighted_interpolation(self) -> None:
        fusion = DecisionLateFusion(weight=0.80)
        p_text = np.array([0.80, 0.40])
        p_image = np.array([0.60, 0.80])
        mask = np.array([True, True])
        expected = 0.80 * p_text + 0.20 * p_image
        np.testing.assert_allclose(fusion.predict_proba(p_text, p_image, mask), expected, atol=1e-6)

    def test_binary_thresholding(self) -> None:
        fusion = DecisionLateFusion(weight=0.80)
        preds = fusion.predict(
            [0.51, 0.49, 0.50, 0.10],
            [0.50, 0.50, 0.50, 0.50],
            [False, False, False, False],
            threshold=0.50,
        )
        np.testing.assert_array_equal(preds, np.array([1, 0, 1, 0]))

    def test_invalid_weight_raises(self) -> None:
        with self.assertRaises(ValueError):
            DecisionLateFusion(weight=1.25)


class TestTrainingAndMetrics(unittest.TestCase):
    """Smoke-test training engine, optimizers, metrics, and McNemar significance."""

    def test_synthetic_training_smoke(self) -> None:
        n = 32
        x = torch.randn(n, 768)
        y = torch.randint(0, 2, (n,))
        ds = TensorDataset(x, y)
        weights = compute_balanced_class_weights(y, torch.device("cpu"))
        result = train_and_evaluate(
            model=Model1IndoBERT(),
            train_dataset=ds,
            val_dataset=ds,
            test_dataset=ds,
            class_weights=weights,
            device=torch.device("cpu"),
            config=TrainConfig(epochs=2, batch_size=16, lr=1e-3, optimizer="nadam", patience=2),
            model_name="SmokeM1",
            verbose=False,
        )
        self.assertEqual(len(result["prob_te"]), n)
        self.assertIn("macro_f1", result["test"])

    def test_all_benchmarked_optimizers_construct(self) -> None:
        model = Model1IndoBERT()
        for opt_name in ("Adam", "NAdam", "Adamax", "Adagrad", "Adadelta", "SGD", "RMSprop"):
            opt = build_optimizer(opt_name, model, lr=1e-3)
            self.assertIsNotNone(opt)

    def test_metrics_and_mcnemar(self) -> None:
        y_true = np.array([0, 0, 1, 1, 0, 1])
        pred_a = np.array([0, 1, 1, 0, 0, 1])
        pred_b = np.array([0, 0, 1, 1, 0, 1])
        metrics = compute_binary_metrics(y_true, pred_b)
        self.assertEqual(metrics["accuracy"], 100.0)
        mc = run_mcnemar_test(y_true, pred_a, pred_b, exact=True)
        self.assertEqual(mc["b_curr_only"], 2)
        self.assertEqual(mc["c_prev_only"], 0)


class TestPreprocessing(unittest.TestCase):
    """Verify text sanitation, slang normalization, and FastText expansion caching."""

    def test_clean_text_removes_noise(self) -> None:
        raw = "RT @user: Kamu JELEK banget tolooolll! https://t.co/abc #viral &amp; jahat 123"
        cleaned = clean_text(raw)
        self.assertNotIn("http", cleaned)
        self.assertNotIn("@user", cleaned)
        self.assertNotIn("&amp;", cleaned)
        self.assertNotIn("rt ", cleaned)
        self.assertTrue(cleaned.islower())

    def test_slang_normalization(self) -> None:
        norm = normalize_slang("gw emg bgt gblk tlol", SLANG_DICT)
        for expected in ("gue", "memang", "banget", "goblok", "tolol"):
            self.assertIn(expected, norm)
        self.assertEqual(preprocess_text("jeleeeek bgt"), "jelek banget")
        self.assertEqual(preprocess_text("saat maaf"), "saat maaf")

    def test_fasttext_expander_fallback_and_cache(self) -> None:
        expander = FastTextExpander(model_path=None)
        self.assertEqual(expander.expand_text_for_tfidf("halo dunia"), "halo dunia")

        class _MockWV:
            def most_similar(self, word: str, topn: int = 5) -> list[tuple[str, float]]:
                return [("anjinggg", 0.85), ("anjir", 0.75), ("kucing", 0.40)]

        expander.wv = _MockWV()
        self.assertEqual(expander.get_similar_words("anjing"), ["anjinggg", "anjir"])
        self.assertIn(("anjing", 5, 0.70), expander._cache)


class TestLocalDataSplits(unittest.TestCase):
    """Optional integrity check verifying zero leakage if local dataset CSVs exist."""

    def test_disjoint_80_10_10_splits(self) -> None:
        paths = [PROCESSED_DIR / f"{split}.csv" for split in ("train", "val", "test")]
        if not all(p.exists() for p in paths):
            self.skipTest("Local dataset splits not present; download from Google Drive to verify.")

        dfs = [pd.read_csv(p) for p in paths]
        self.assertEqual(sum(len(df) for df in dfs), 61110)
        sets = [set(df["tweet_id"]) for df in dfs]
        self.assertEqual(len(sets[0].intersection(sets[1])), 0)
        self.assertEqual(len(sets[0].intersection(sets[2])), 0)
        self.assertEqual(len(sets[1].intersection(sets[2])), 0)


if __name__ == "__main__":
    unittest.main()
