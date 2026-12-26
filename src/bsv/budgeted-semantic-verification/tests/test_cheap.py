import tempfile
import unittest

from pathlib import Path

import numpy as np
import pandas as pd

from bsv.cheap import (
    fit_cheap,
    load_scorer,
    save_scorer,
    log_odds
)

from bsv.data import DataError

from bsv.features import (
    FEATURE_NAMES,
    extract_evidence,
    evidence_matrix
)

from bsv.train_cheap import evaluate


def fixture(partition, prefix, marker):

    rows = []

    for i in range(12):

        y = i % 2

        rows.append({

            "id": f"{prefix}-r{i}",

            "source_id": f"{prefix}-s{i//2}",

            "context": "The correct amount is 10.",

            "response": (
                f"{marker} correct 10."
                if y == 0
                else f"{marker} invented 99."
            ),

            "task_type": "QA",

            "partition": partition,

            "y": y,

            "y_strict": y

        })

    return pd.DataFrame(rows)


class FeatureTests(unittest.TestCase):

    def test_23_features(self):

        features = extract_evidence(
            "The total is 1,000 in Delhi.",
            "The total is 1,000 in Delhi. It is 99 in Paris.",
            "QA"
        )

        result = dict(zip(FEATURE_NAMES, features))

        self.assertEqual(len(features), 23)

        self.assertEqual(result["number_mentions"], 2)

        self.assertEqual(
            result["unsupported_number_mentions"],
            1
        )

        self.assertEqual(
            result["unsupported_capitalized_mentions"],
            1
        )

        self.assertEqual(result["sentence_count"], 2)

        self.assertEqual(result["task_qa"], 1)

    def test_empty_response(self):

        features = extract_evidence(
            "evidence", "", "Summary"
        )

        self.assertEqual(len(features), 23)

        self.assertTrue(np.isfinite(features).all())

        self.assertEqual(features[0], 0)

    def test_metadata_not_used_as_features(self):

        frame = fixture("model_fit", "m", "train")

        original = evidence_matrix(frame)

        frame["id"] = "changed"
        frame["source_id"] = "changed"
        frame["y"] = 1 - frame["y"]

        np.testing.assert_array_equal(
            original,
            evidence_matrix(frame)
        )

    def test_invalid_inputs(self):

        with self.assertRaises(DataError):
            extract_evidence("", "response", "QA")

        with self.assertRaises(DataError):
            extract_evidence("context", "response", "wrong")


class CheapTests(unittest.TestCase):

    def setUp(self):

        self.model = fixture(
            "model_fit", "m", "trainword"
        )

        self.cal = fixture(
            "policy_fit", "c", "calibrationonlyword"
        )

    def test_model_fit_only_vocabulary(self):

        scorer = fit_cheap(self.model, self.cal)

        self.assertIn(
            "trainword",
            scorer.vectorizer.vocabulary_
        )

        self.assertNotIn(
            "calibrationonlyword",
            scorer.vectorizer.vocabulary_
        )

        np.testing.assert_allclose(
            scorer.evidence_scaler.mean_,
            evidence_matrix(self.model).mean(axis=0)
        )

        self.assertEqual(
            scorer.classifier.class_weight,
            "balanced"
        )

        self.assertIsNone(
            scorer.calibrator.class_weight
        )

    def test_source_leakage(self):

        bad = self.cal.copy()

        bad.loc[0, "source_id"] = (
            self.model.source_id.iloc[0]
        )

        with self.assertRaises(DataError):
            fit_cheap(self.model, bad)

        with self.assertRaises(DataError):
            fit_cheap(
                self.model,
                self.cal.assign(partition="test")
            )

    def test_probabilities_and_model_saving(self):

        scorer = fit_cheap(self.model, self.cal)

        frame = fixture(
            "fusion_fit", "v", "validation"
        )

        scores = scorer.scores(frame)

        p = scores["p_cheap"]

        self.assertTrue(
            ((p >= 0) & (p <= 1)).all()
        )

        np.testing.assert_allclose(
            scores["cheap_log_odds"],
            log_odds(p)
        )

        self.assertTrue(
            np.isfinite(log_odds(np.array([0, 1]))).all()
        )

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "scorer.joblib"

            save_scorer(scorer, path)

            loaded = load_scorer(path)

            np.testing.assert_allclose(
                loaded.predict_probability(frame),
                p
            )

    def test_metrics(self):

        result = evaluate(
            np.array([0, 1]),
            np.array([0.2, 0.8])
        )

        self.assertEqual(result["auroc"], 1.0)

        self.assertEqual(result["f1_at_0_5"], 1.0)


if __name__ == "__main__":
    unittest.main()