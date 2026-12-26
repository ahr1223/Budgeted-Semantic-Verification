from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from scipy import sparse
from scipy.special import expit

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import DataError, INPUT_COLUMNS
from .features import FEATURE_NAMES, evidence_matrix, word_tokens


EPS = 1e-12
MODEL_FORMAT_VERSION = 1


def require_training_partition(frame, expected, label):

    required = {
        *INPUT_COLUMNS,
        "id",
        "source_id",
        "partition",
        label
    }

    if not required.issubset(frame.columns):
        raise DataError("Missing training columns")

    if frame.empty or set(frame.partition) != {expected}:
        raise DataError(f"Expected exclusively {expected} rows")

    if frame.id.duplicated().any() or frame.source_id.isna().any():
        raise DataError("Duplicate response or missing source ID")

    if not frame[label].isin([0, 1]).all():
        raise DataError("Invalid binary labels")

    if set(frame[label].unique()) != {0, 1}:
        raise DataError("Both binary classes are required")

    return frame[label].to_numpy(dtype=np.int64)


def log_odds(probabilities):

    p = np.clip(
        np.asarray(probabilities, dtype=np.float64),
        EPS,
        1 - EPS
    )

    return np.log(p) - np.log1p(-p)


@dataclass
class CheapScorer:

    vectorizer: TfidfVectorizer
    evidence_scaler: StandardScaler
    classifier: LogisticRegression
    calibrator: LogisticRegression

    label: str
    fit_sources: frozenset
    policy_fit_sources: frozenset

    version: int = MODEL_FORMAT_VERSION

    def matrix(self, frame):

        if frame.empty:
            raise DataError("Cannot score zero rows")

        evidence = evidence_matrix(frame)

        lexical = self.vectorizer.transform(
            frame["response"]
        )

        normalized = self.evidence_scaler.transform(
            evidence
        )

        return sparse.hstack(
            [
                lexical,
                sparse.csr_matrix(normalized)
            ],
            format="csr"
        )

    def decision_function(self, frame):

        matrix = self.matrix(frame)

        return self.classifier.decision_function(matrix)

    def scores(self, frame):

        raw_logits = self.decision_function(frame)

        raw_probability = expit(raw_logits)

        calibrated_probability = (
            self.calibrator.predict_proba(
                raw_logits.reshape(-1, 1)
            )[:, 1]
        )

        return {

            "cheap_raw_logit": raw_logits,

            "cheap_uncalibrated_probability":
                raw_probability,

            "p_cheap":
                calibrated_probability,

            "cheap_log_odds":
                log_odds(calibrated_probability)

        }

    def predict_probability(self, frame):

        return self.scores(frame)["p_cheap"]

    def score_one(self, context, response, task_type):

        frame = pd.DataFrame([{
            "context": context,
            "response": response,
            "task_type": task_type
        }])

        return float(
            self.predict_probability(frame)[0]
        )


def fit_cheap(model_fit, policy_fit, seed=42, label="y"):

    if label not in {"y", "y_strict"}:
        raise DataError("Unsupported target label")

    y_model = require_training_partition(
        model_fit,
        "model_fit",
        label
    )

    y_policy = require_training_partition(
        policy_fit,
        "policy_fit",
        label
    )

    model_sources = frozenset(model_fit.source_id)
    policy_sources = frozenset(policy_fit.source_id)

    if model_sources & policy_sources:
        raise DataError(
            "Model-Fit and Policy-Fit source leakage"
        )

    if set(model_fit.id) & set(policy_fit.id):
        raise DataError("Response ID overlap")


    # Extract 23 evidence-aware features

    model_evidence = evidence_matrix(model_fit)

    policy_evidence = evidence_matrix(policy_fit)


    # TF-IDF: fit only on Model-Fit

    tfidf = TfidfVectorizer(
        tokenizer=word_tokens,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        max_features=3000,
        norm="l2",
        dtype=np.float64
    )

    model_tfidf = tfidf.fit_transform(
        model_fit["response"]
    )


    # Scale evidence features using Model-Fit only

    scaler = StandardScaler()

    model_evidence_scaled = scaler.fit_transform(
        model_evidence
    )


    # Combine TF-IDF and evidence features

    X_model = sparse.hstack(
        [
            model_tfidf,
            sparse.csr_matrix(model_evidence_scaled)
        ],
        format="csr"
    )


    # Logistic Regression: L2 regularization is default

    classifier = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=2000,
        random_state=seed
    )

    classifier.fit(X_model, y_model)

    if np.max(classifier.n_iter_) >= classifier.max_iter:
        raise DataError(
            "Cheap classifier did not converge"
        )


    # Transform Policy-Fit without fitting again

    X_policy = sparse.hstack(
        [
            tfidf.transform(policy_fit["response"]),

            sparse.csr_matrix(
                scaler.transform(policy_evidence)
            )
        ],
        format="csr"
    )

    policy_logits = classifier.decision_function(
        X_policy
    ).reshape(-1, 1)


    # Platt calibration: fit only on Policy-Fit

    calibrator = LogisticRegression(
        C=np.inf,
        solver="lbfgs",
        class_weight=None,
        max_iter=2000,
        random_state=seed
    )

    calibrator.fit(policy_logits, y_policy)

    if np.max(calibrator.n_iter_) >= calibrator.max_iter:
        raise DataError(
            "Platt calibration did not converge"
        )

    return CheapScorer(
        vectorizer=tfidf,
        evidence_scaler=scaler,
        classifier=classifier,
        calibrator=calibrator,
        label=label,
        fit_sources=model_sources,
        policy_fit_sources=policy_sources
    )


def save_scorer(scorer, path):

    joblib.dump(scorer, path, compress=3)


def load_scorer(path):

    # Load only trusted model artifacts.
    scorer = joblib.load(path)

    if not isinstance(scorer, CheapScorer):
        raise DataError("Invalid cheap scorer artifact")

    if scorer.version != MODEL_FORMAT_VERSION:
        raise DataError("Incompatible model version")

    if scorer.evidence_scaler.n_features_in_ != len(FEATURE_NAMES):
        raise DataError("Feature schema mismatch")

    return scorer