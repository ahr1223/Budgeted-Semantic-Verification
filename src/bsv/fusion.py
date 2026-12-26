import argparse
import json
import tempfile

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cheap import log_odds
from .data import DataError
from .prepare import sha256, write_json
from .train_cheap import load_processed, evaluate
from .nli import chunk_context, eligible_sentences

from .routing import (
    BUDGETS,
    probabilities,
    choose_tau,
    route_mask,
    combine_scores,
    online_cutoffs
)


SPLITS = (
    "fusion_fit",
    "risk_calibration",
    "test"
)

KEYS = [
    "id",
    "source_id",
    "partition"
]


# ------------------------------------------------
# Load and validate saved prediction files
# ------------------------------------------------

def read_scores(path, expected, columns):

    scores = pd.read_csv(
        path,
        dtype={key: str for key in KEYS}
    )

    required = KEYS + columns

    if not set(required).issubset(scores.columns):
        raise DataError(f"{path}: missing columns")

    if scores.id.duplicated().any():
        raise DataError(f"{path}: duplicate IDs")

    if len(scores) != len(expected):
        raise DataError(f"{path}: missing score rows")

    aligned = expected[KEYS].merge(

        scores[required],

        on=KEYS,

        how="left",

        validate="one_to_one",

        indicator=True
    )

    if not aligned["_merge"].eq("both").all():
        raise DataError(
            f"{path}: score membership mismatch"
        )

    return aligned.drop(columns="_merge")


# ------------------------------------------------
# Load Phase 2 and Phase 3 results
# ------------------------------------------------
def validate_nli_evidence(frame, original, partition):
    missing = ~frame.nli_status.eq("ok")

    if missing.any():

        if partition != "risk_calibration":
            raise DataError(
                f"{partition}: Missing NLI outside calibration"
            )

        raw = original.set_index("id")

        for row in frame.loc[missing].itertuples(index=False):

            evidence = raw.loc[row.id]

            if not chunk_context(evidence.context):
                expected = "no_context"

            elif not eligible_sentences(evidence.response):
                expected = "no_eligible_sentence"

            else:
                raise DataError(
                    f"{row.id}: Missing NLI for eligible evidence"
                )

            if (
                row.nli_status != expected
                or not pd.isna(row.nli_risk)
            ):
                raise DataError(
                    f"{row.id}: Invalid unavailable NLI status"
                )

    probabilities(frame.loc[~missing, "nli_risk"])

def load_inputs(data_dir, cheap_dir, nli_dir):

    frames, provenance, hashes = load_processed(
        data_dir
    )

    cheap_meta = json.loads(

        (cheap_dir / "metrics.json").read_text(
            encoding="utf-8"
        )

    )

    nli_meta = json.loads(

        (nli_dir / "run_config.json").read_text(
            encoding="utf-8"
        )

    )

    if cheap_meta["label"] != "y":
        raise DataError(
            "Primary fusion requires y-trained cheap scorer"
        )

    if cheap_meta["dataset_partition_sha256"] != hashes:
        raise DataError("Cheap scorer dataset mismatch")

    if (
        nli_meta["limit"] is not None
        or not set(SPLITS).issubset(
            nli_meta["partitions"]
        )
    ):
        raise DataError(
            "Incomplete NLI run. Do not use smoke-test results."
        )

    for name in SPLITS:

        if nli_meta["partition_sha256"].get(name) != hashes[name]:
            raise DataError(
                f"NLI dataset hash mismatch: {name}"
            )

    merged = {}

    for name in SPLITS:

        cheap = read_scores(

            cheap_dir / f"scores_{name}.csv",

            frames[name],

            ["p_cheap", "cheap_log_odds"]

        )

        semantic = read_scores(

            nli_dir / f"scores_{name}.csv",

            frames[name],

            ["nli_risk", "nli_status"]

        )

        frame = cheap.merge(

            semantic,

            on=KEYS,

            validate="one_to_one"

        )

        p = probabilities(frame.p_cheap)

        if not np.allclose(

            frame.cheap_log_odds,

            log_odds(p),

            atol=1e-8,

            rtol=1e-7

        ):
            raise DataError("Cheap log-odds mismatch")

        # if not frame.nli_status.eq("ok").all():
        #     raise DataError(
        #         f"{name}: Missing NLI evidence. "
        #         "Do not invent or impute scores."
        #     )

        # probabilities(frame.nli_risk)
        validate_nli_evidence(
            frame,
            frames[name],
            name,
        )
        merged[name] = frame


    # Only Fusion-Fit labels are used here.

    merged["fusion_fit"] = merged["fusion_fit"].merge(

        frames["fusion_fit"][KEYS + ["y"]],

        on=KEYS,

        validate="one_to_one"

    )

    return merged, provenance, hashes, nli_meta


# ------------------------------------------------
# Create the two fusion features
# ------------------------------------------------

def fusion_matrix(frame):

    p = probabilities(frame.p_cheap)

    risk = probabilities(frame.nli_risk)

    if p.shape != risk.shape:
        raise DataError("Cheap/NLI length mismatch")

    return np.column_stack([

        log_odds(p),

        risk

    ])


# ------------------------------------------------
# Train fusion model on Fusion-Fit only
# ------------------------------------------------

def fit_fusion(frame, seed=42):

    if (
        frame.empty
        or set(frame.partition) != {"fusion_fit"}
    ):
        raise DataError(
            "Fusion may be fitted ONLY on fusion_fit"
        )

    if frame.id.duplicated().any():
        raise DataError("Duplicate Fusion-Fit IDs")

    y = frame.y.to_numpy()

    if set(np.unique(y)) != {0, 1}:
        raise DataError("Both classes required")


    # F1-optimal cheap threshold

    tau, best_f1 = choose_tau(

        y,

        frame.p_cheap

    )


    # Standardization + Logistic Regression

    model = make_pipeline(

        StandardScaler(),

        LogisticRegression(

            C=1.0,

            class_weight=None,

            solver="lbfgs",

            max_iter=2000,

            random_state=seed

        )

    )

    model.fit(
        fusion_matrix(frame),
        y
    )

    if model[-1].n_iter_.max() >= model[-1].max_iter:
        raise DataError("Fusion did not converge")

    return model, tau, best_f1


# ------------------------------------------------
# Main budgeted fusion pipeline
# ------------------------------------------------

def run(
    data_dir,
    cheap_dir,
    nli_dir,
    output_dir
):

    frames, provenance, hashes, nli_meta = load_inputs(

        data_dir,

        cheap_dir,

        nli_dir

    )

    seed = provenance["effective_seed"]

    if output_dir.exists() and any(output_dir.iterdir()):
        raise DataError("Output directory is not empty")

    model, tau, best_f1 = fit_fusion(

        frames["fusion_fit"],

        seed

    )


    # Percentile cutoffs for future single-query demo.
    # Only cheap scores, not risk-calibration labels.

    policy_val = pd.concat([

        frames["fusion_fit"].p_cheap,

        frames["risk_calibration"].p_cheap

    ])

    cutoffs = online_cutoffs(

        policy_val,

        tau

    )

    report = {

        "seed": seed,

        "variant": "min_nli",

        "tau_val": tau,

        "fusion_fit_cheap_f1_at_tau": best_f1,

        "paper_tau_reference": 0.375,

        "online_cutoffs_policy_val": cutoffs,

        "budgets": list(BUDGETS),

        "routing_count": "floor(n*B/100)",

        "tie_break": "lexicographic response ID",

        "fusion_fit_rows": len(frames["fusion_fit"]),

        "partition_sha256": hashes,

        "nli_settings": nli_meta["settings"],

        "input_score_sha256": {

            name: {

                "cheap": sha256(
                    cheap_dir / f"scores_{name}.csv"
                ),

                "nli": sha256(
                    nli_dir / f"scores_{name}.csv"
                )

            }

            for name in SPLITS

        },

        "routing_counts": {},

        "test_metrics": "deferred",
        "missing_nli_policy": (
        "Routed unavailable NLI -> human review"
),

"missing_nli_rows": {
    name: int(frame.nli_risk.isna().sum())
    for name, frame in frames.items()
},
        

    }

    output_dir.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    with tempfile.TemporaryDirectory(

        prefix=".fusion-",

        dir=output_dir.parent

    ) as tmp:

        stage = Path(tmp) / "complete"
        stage.mkdir()


        # Save fitted model and frozen routing policy

        joblib.dump(

            {

                "model": model,

                "tau_val": tau,

                "online_cutoffs": cutoffs,

                "variant": "min_nli"

            },

            stage / "fusion.joblib",

            compress=3

        )


        for name, frame in frames.items():

            p = frame.p_cheap.to_numpy()

            available = frame.nli_status.eq("ok").to_numpy()

            fused = np.full(len(frame), np.nan)

            if available.any():
                fused[available] = model.predict_proba(
                    fusion_matrix(frame.loc[available])
                )[:, 1]

            base = frame[

                KEYS + [

                    "p_cheap",

                    "cheap_log_odds",

                    "nli_risk"

                ]

            ].copy()

            base["p_fused"] = fused

            base["uncertainty"] = np.abs(p - tau)


            # Save per-response scores for experiments.

            base.to_csv(

                stage / f"base_{name}.csv",

                index=False

            )

            rows = []

            report["routing_counts"][name] = {}

            for router in ("uncertainty", "entropy"):

                for budget in BUDGETS:

                    mask = route_mask(

                        p,

                        frame.id,

                        tau,

                        budget,

                        router,

                        seed

                    )

                    result = base[

                        KEYS + [

                            "p_cheap",

                            "uncertainty"

                        ]

                    ].copy()

                    result["router"] = router

                    result["budget"] = budget

                    result["nli_triggered"] = mask

                    result["final_score"] = combine_scores(

                        p,

                        fused,

                        mask

                    )

                    rows.append(result)

                    report["routing_counts"][name][
                        f"{router}_{budget}"
                    ] = int(mask.sum())

            pd.concat(

                rows,

                ignore_index=True

            ).to_csv(

                stage / f"scores_{name}.csv",

                index=False

            )


        # Diagnostic metrics only.
        # This is NOT held-out test performance.

        y = frames["fusion_fit"].y.to_numpy()

        report["fusion_fit_diagnostic"] = {

            "cheap": evaluate(

                y,

                frames["fusion_fit"].p_cheap.to_numpy()

            ),

            "full_fusion_in_sample": evaluate(

                y,

                model.predict_proba(

                    fusion_matrix(
                        frames["fusion_fit"]
                    )

                )[:, 1]

            )

        }

        write_json(

            stage / "summary.json",

            report

        )

        if output_dir.exists():
            output_dir.rmdir()

        stage.rename(output_dir)

    return report


# ------------------------------------------------
# CLI
# ------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--data-dir",

        type=Path,

        default=Path("data/processed/seed42")

    )

    parser.add_argument(

        "--cheap-dir",

        type=Path,

        default=Path(
            "artifacts/models/cheap/seed42/y"
        )

    )

    parser.add_argument(

        "--nli-dir",

        type=Path,

        default=Path("artifacts/nli/seed42")

    )

    parser.add_argument(

        "--output-dir",

        type=Path,

        default=Path("artifacts/fusion/seed42")

    )

    args = parser.parse_args()

    report = run(

        args.data_dir,

        args.cheap_dir,

        args.nli_dir,

        args.output_dir

    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":

    main()