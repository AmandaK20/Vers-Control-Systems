import unittest

import numpy as np
import pandas as pd
from scipy import sparse

from src.preprocessing import get_task_splits


class SparsePreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(42)
        n_rows = 240
        cls.df = pd.DataFrame({
            "target_fraud": np.tile([0, 1], n_rows // 2),
            "target_late_delivery": np.tile([0, 1, 1, 0], n_rows // 4),
            "target_sales": rng.uniform(10, 1000, n_rows),
            "target_quantity": rng.uniform(1, 10, n_rows),
            "Order Item Quantity": rng.randint(1, 10, n_rows),
            "Sales": rng.uniform(10, 1000, n_rows),
            "numeric_feature": rng.normal(size=n_rows),
            "category_feature": [f"category_{i % 100}" for i in range(n_rows)],
        })

    def test_all_tasks_return_sparse_float32_features(self):
        for task in ("fraud", "late_delivery", "sales", "product_quantity"):
            with self.subTest(task=task):
                X_train, X_test, y_train, y_test = get_task_splits(
                    self.df, task=task, seed=42
                )
                self.assertTrue(sparse.issparse(X_train))
                self.assertTrue(sparse.issparse(X_test))
                self.assertEqual(X_train.dtype, np.float32)
                self.assertEqual(X_test.dtype, np.float32)
                self.assertEqual(X_train.shape[0], len(y_train))
                self.assertEqual(X_test.shape[0], len(y_test))
                self.assertEqual(X_train.shape[1], X_test.shape[1])

    def test_classification_split_is_80_20_and_stratified(self):
        X_train, X_test, y_train, y_test = get_task_splits(
            self.df, task="fraud", seed=42
        )
        self.assertEqual(X_train.shape[0], 192)
        self.assertEqual(X_test.shape[0], 48)
        self.assertAlmostEqual(float(np.mean(y_train)), float(np.mean(y_test)))

    def test_product_quantity_target_is_not_used_as_a_feature(self):
        X_train, X_test, y_train, y_test = get_task_splits(
            self.df, task="product_quantity", seed=42
        )
        self.assertEqual(X_train.shape[1], 101)
        self.assertEqual(X_test.shape[1], 101)
        self.assertEqual(len(y_train), 192)
        self.assertEqual(len(y_test), 48)


if __name__ == "__main__":
    unittest.main()
