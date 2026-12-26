import argparse
import json
import platform
import tempfile
import time

from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score
)

from threadpoolctl import threadpool_limits

from .cheap import (
    fit_cheap,
    load_scorer,
    save_scorer
)

from .data import (
    DataError,
    INPUT_COLUMNS,
    PARTITIONS,
    SplitSpec,
    read_jsonl,
    summarize,
    validate_partitions
)

from .features import FEATURE_NAMES

from .prepare import (
    check_dataset_contract,
    sha256,
    write_json
)


def load_processed(data_dir):

    provenance = json.loads(
        (data_dir / "provenance.json").read_text(
            encoding="utf-8"
        )
    )

    config = provenance["config"]
    seed = provenance["effective_seed"]

    spec = SplitSpec(
        **{
            key: config[key]
            for key in (
                "model_fit_sources",
                "policy_fit_sources",
                "policy_val_sources",
                "fusion_fit_sources",
                "risk_calibration_sources"
            )
        },
        seed=seed
    )

    frames = {}

    required = {
        *INPUT_COLUMNS,
        "id",
        "source_id",
        "official_split",
        "partition",
        "model",
        "y",
        "y_strict"
    }

    for name in PARTITIONS:

        frame = pd.DataFrame(
            read_jsonl(data_dir / f"{name}.jsonl")
        )

        if not required.issubset(frame.columns):
            raise DataError(
                f"{name}: missing required columns"
            )

        if frame.empty or set(frame.partition) != {name}:
            raise DataError(
                f"{name}: invalid partition membership"
            )

        frames[name] = frame

    full = pd.concat(
        frames.values(),
        ignore_index=True
    )

    # Leakage and dataset size validation

    validate_partitions(full, spec)

    check_dataset_contract(
        summarize(full),
        config
    )


    # Verify against Phase 1 manifests

    response_cols = [
        "id",
        "source_id",
        "task_type",
        "official_split",
        "partition"
    ]

    source_cols = [
        "source_id",
        "task_type",
        "official_split",
        "partition"
    ]

    checks = [

        (
            "response_manifest.csv",
            response_cols,
            full[response_cols],
            "id"
        ),

        (
            "source_manifest.csv",
            source_cols,
            full[source_cols].drop_duplicates(),
            "source_id"
        )

    ]

    for filename, columns, expected, key in checks:

        actual = pd.read_csv(
            data_dir / filename,
            dtype=str,
            keep_default_na=False
        )

        if not set(columns).issubset(actual.columns):
            raise DataError(f"{filename}: missing columns")

        if actual[key].duplicated().any():
            raise DataError(f"{filename}: duplicate ID")

        actual = (
            actual[columns]
            .sort_values(key)
            .reset_index(drop=True)
        )

        expected = (
            expected[columns]
            .astype(str)
            .sort_values(key)
            .reset_index(drop=True)
        )

        if not actual.equals(expected):
            raise DataError(
                f"{filename}: manifest mismatch"
            )

    hashes = {
        name: sha256(data_dir / f"{name}.jsonl")
        for name in PARTITIONS
    }

    return frames, provenance, hashes


def evaluate(y, probabilities):

    if set(np.unique(y)) != {0, 1}:
        raise DataError(
            "Both classes are required for evaluation"
        )

    return {

        "auroc": float(
            roc_auc_score(y, probabilities)
        ),

        "average_precision": float(
            average_precision_score(y, probabilities)
        ),

        "brier": float(
            brier_score_loss(y, probabilities)
        ),

        "f1_at_0_5": float(
            f1_score(
                y,
                probabilities >= 0.5,
                zero_division=0
            )
        )

    }


def benchmark_cpu(scorer, frame, seed, n=50):

    sample = frame.sample(
        n=min(n, len(frame)),
        random_state=seed
    )

    records = list(
        sample.loc[:, list(INPUT_COLUMNS)]
        .itertuples(index=False, name=None)
    )

    times = []

    with threadpool_limits(limits=1):

        # Warm-up queries

        for row in records[:5]:
            scorer.score_one(*row)

        # Actual latency measurement

        for row in records:

            start = time.perf_counter_ns()

            scorer.score_one(*row)

            end = time.perf_counter_ns()

            times.append(
                (end - start) / 1e6
            )

    return {

        "partition": "fusion_fit",

        "queries": len(times),

        "threads": 1,

        "mean_ms": float(np.mean(times)),

        "median_ms": float(np.median(times)),

        "p95_ms": float(np.percentile(times, 95)),

        "scope": (
            "Single-query feature extraction, "
            "transform, classification and calibration"
        ),

        "platform": platform.platform(),

        "processor": platform.processor()
    }


def run(data_dir, output_dir, label="y"):

    frames, provenance, hashes = load_processed(data_dir)

    seed = provenance["effective_seed"]

    if output_dir.exists() and any(output_dir.iterdir()):
        raise DataError(
            f"Output directory not empty: {output_dir}"
        )

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with tempfile.TemporaryDirectory(
        prefix=".cheap-",
        dir=output_dir.parent
    ) as temp:

        stage = Path(temp) / "complete"
        stage.mkdir()

        with threadpool_limits(limits=1):

            print("Training cheap scorer...")

            scorer = fit_cheap(
                frames["model_fit"],
                frames["policy_fit"],
                seed=seed,
                label=label
            )

            save_scorer(
                scorer,
                stage / "cheap_scorer.joblib"
            )

            restored = load_scorer(
                stage / "cheap_scorer.joblib"
            )

            # Verify saved model predictions

            sample = frames["fusion_fit"].iloc[:5]

            np.testing.assert_allclose(
                scorer.predict_probability(sample),
                restored.predict_probability(sample)
            )

            metrics = {}

            for name, frame in frames.items():

                print(f"Scoring {name}...")

                scores = restored.scores(frame)

                result = frame[
                    ["id", "source_id", "partition"]
                ].copy()

                for key, value in scores.items():
                    result[key] = value

                result.to_csv(
                    stage / f"scores_{name}.csv",
                    index=False
                )


                # Only Fusion-Fit diagnostic evaluation.
                # No test or risk-calibration label evaluation.

                if name == "fusion_fit":

                    y = frame[label].to_numpy(dtype=int)

                    metrics[name] = {

                        "uncalibrated": evaluate(
                            y,
                            scores[
                                "cheap_uncalibrated_probability"
                            ]
                        ),

                        "platt_calibrated": evaluate(
                            y,
                            scores["p_cheap"]
                        )

                    }

            latency = benchmark_cpu(
                restored,
                frames["fusion_fit"],
                seed
            )

        report = {

            "seed": seed,

            "label": label,

            "model_fit_rows": len(frames["model_fit"]),

            "policy_fit_rows": len(frames["policy_fit"]),

            "fusion_fit_rows": len(frames["fusion_fit"]),

            "tfidf_features": len(
                restored.vectorizer.vocabulary_
            ),

            "evidence_features": len(FEATURE_NAMES),

            "total_features":
                restored.classifier.n_features_in_,

            "classifier": {

                "C": 1.0,

                "class_weight": "balanced",

                "solver": "lbfgs",

                "iterations": int(
                    restored.classifier.n_iter_[0]
                )

            },

            "platt": {

                "slope": float(
                    restored.calibrator.coef_[0, 0]
                ),

                "intercept": float(
                    restored.calibrator.intercept_[0]
                ),

                "regularization": "none",

                "class_weight": None

            },

            "diagnostic_metrics": metrics,

            "cpu_latency": latency,

            "test_metrics": "Deferred to Phase 6",

            "risk_calibration_metrics": "Deferred to Phase 5",

            "dataset_partition_sha256": hashes,

            "python": platform.python_version(),

            "scikit_learn": sklearn.__version__,

            "feature_names": list(FEATURE_NAMES)

        }

        write_json(
            stage / "metrics.json",
            report
        )

        if output_dir.exists():
            output_dir.rmdir()

        stage.rename(output_dir)

    return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed/seed42")
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "artifacts/models/cheap/seed42/y"
        )
    )

    parser.add_argument(
        "--label",
        choices=["y", "y_strict"],
        default="y"
    )

    args = parser.parse_args()

    try:

        report = run(
            args.data_dir,
            args.output_dir,
            args.label
        )

        print(json.dumps(report, indent=2))

    except (DataError, FileNotFoundError) as error:

        parser.exit(
            1,
            f"Phase 2 failed: {error}\n"
        )


if __name__ == "__main__":
    main()