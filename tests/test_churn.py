import unittest

import numpy as np

from src.data import add_features, generate_customers, stratified_split
from src.model import LogisticRegressionGD, roc_auc, sigmoid


class TestData(unittest.TestCase):
    def test_churn_is_imbalanced_but_present(self):
        frame = generate_customers(2000, seed=1)
        rate = frame["churn"].mean()
        self.assertTrue(0.05 < rate < 0.45)

    def test_stratified_split_preserves_rate(self):
        frame = generate_customers(3000, seed=2)
        train, test = stratified_split(frame)
        self.assertAlmostEqual(train["churn"].mean(), test["churn"].mean(), delta=0.02)
        self.assertEqual(len(train) + len(test), 3000)

    def test_derived_features_finite(self):
        feats = add_features(generate_customers(300, seed=3))
        self.assertTrue(np.isfinite(feats.to_numpy()).all())


class TestModel(unittest.TestCase):
    def test_sigmoid_bounds(self):
        self.assertAlmostEqual(float(sigmoid(0.0)), 0.5)
        self.assertTrue(0 < float(sigmoid(-50)) < float(sigmoid(50)) < 1)

    def test_learns_separable_data_and_loss_decreases(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(-2, 0.5, (150, 2)), rng.normal(2, 0.5, (150, 2))])
        y = np.array([0] * 150 + [1] * 150)
        model = LogisticRegressionGD(epochs=300).fit(X, y)
        self.assertLess(model.loss_history_[-1], model.loss_history_[0])
        self.assertGreater(roc_auc(y, model.predict_proba(X)), 0.99)

    def test_roc_auc_perfect_and_reversed(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)
        self.assertAlmostEqual(roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)

    def test_balanced_weights_upweight_minority(self):
        model = LogisticRegressionGD(class_weight="balanced")
        w = model._sample_weights(np.array([0, 0, 0, 1]))
        self.assertGreater(w[-1], w[0])


if __name__ == "__main__":
    unittest.main()
