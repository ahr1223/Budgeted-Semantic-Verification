import argparse
import json
import tempfile

from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import beta

from .data import DataError
from .fusion import read_scores
from .prepare import sha256, write_json
from .routing import optional_probabilities
from .train_cheap import load_processed

from .routing import (
    BUDGETS,
    probabilities,
    route_mask,
    combine_scores,
    online_cutoffs
)


ALPHAS = (0.05, 0.10, 0.15, 0.20)

DELTA = 0.05

KEYS = ["id", "source_id", "partition"]


# ------------------------------------------------
# 1. Clopper-Pearson upper confidence bound
# ------------------------------------------------

def cp_upper(k, n, delta=DELTA):

    # k = number of hallucinated accepted responses
    # n = total accepted responses

    if (
        not isinstance(k, Integral)
        or not isinstance(n, Integral)
        or isinstance(k, bool)
        or isinstance(n, bool)
        or not 0 <= k <= n
    ):
        raise DataError("Expected integer counts 0 <= k <= n")

    if not 0 < delta < 1:
        raise DataError("Invalid delta")

    if n == 0 or k == n:
        return 1.0

    return float(
        beta.ppf(
            1 - delta,
            k + 1,
            n - k
        )
    )


# ------------------------------------------------
# 2. Threshold grid from Fusion-Fit ONLY
# ------------------------------------------------

def grid_from_fit(fit_scores, quantiles):

    scores = probabilities(fit_scores)

    q = np.asarray(
        quantiles,
        dtype=float
    )

    if (
        q.ndim != 1
        or not len(q)
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or np.any(q > 1)
        or np.any(np.diff(q) <= 0)
    ):
        raise DataError("Invalid quantile grid")

    thresholds = np.quantile(

        scores,

        q,

        method="linear"

    )

    return np.unique(thresholds)


# ------------------------------------------------
# 3. Fixed-Sequence Testing
# ------------------------------------------------

def fixed_sequence(
    scores,
    labels,
    thresholds,
    alpha,
    delta=DELTA
):

    scores = optional_probabilities(scores)

    y = np.asarray(labels)

    thresholds = np.asarray(
        thresholds,
        dtype=float
    )

    if (
        y.shape != scores.shape
        or not np.isin(y, [0, 1]).all()
    ):
        raise DataError("Invalid calibration labels")

    if (
        thresholds.ndim != 1
        or not len(thresholds)
        or not np.isfinite(thresholds).all()
        or np.any(thresholds < 0)
        or np.any(thresholds > 1)
        or np.any(np.diff(thresholds) <= 0)
    ):
        raise DataError("Invalid threshold sequence")

    if not 0 < alpha < 1 or not 0 < delta < 1:
        raise DataError("Invalid alpha or delta")

    trace = []

    selected = None

    for threshold in thresholds:

        accepted = np.isfinite(scores) & (scores <= threshold)

        n = int(accepted.sum())

        k = int(y[accepted].sum())

        upper = cp_upper(k, n, delta)

        passed = bool(
            n > 0 and upper <= alpha
        )

        row = {

            "threshold": float(threshold),

            "accepted": n,

            "errors": k,

            "coverage": n / len(scores),

            "empirical_risk":
                k / n if n else None,

            "upper_bound": upper,

            "passed": passed

        }

        trace.append(row)


        # Most important FST rule:
        # immediately stop at first failure.

        if not passed:
            break

        selected = row

    return {

        "threshold":
            selected["threshold"] if selected else None,

        "status":
            "accept_rule" if selected else "abstain",

        "selected": selected,

        "trace": trace,

        "grid_size": len(thresholds),

        "tested_count": len(trace)

    }


# ------------------------------------------------
# 4. Final scores for batch and online routing
# ------------------------------------------------

def final_scores(frame, tau, budget, mode, cutoffs):

    p = probabilities(frame.p_cheap)

    if mode == "batch":

        routed = route_mask(

            p,

            frame.id,

            tau,

            budget

        )

    elif mode == "online":

        if budget == 0:

            routed = np.zeros(
                len(p),
                dtype=bool
            )

        elif budget == 100:

            routed = np.ones(
                len(p),
                dtype=bool
            )

        else:

            routed = (

                np.abs(p - tau)

                <= cutoffs[str(budget)]

            )

    else:

        raise DataError("Unknown routing mode")

    return combine_scores(

        p,

        frame.p_fused,

        routed

    )
# ------------------------------------------------
# 5. Execute risk calibration
# ------------------------------------------------

def run(data_dir, fusion_dir, output_dir, quantiles):

    frames, provenance, hashes = load_processed(
        data_dir
    )

    summary_path = fusion_dir / "summary.json"

    meta = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    if (
        meta["partition_sha256"] != hashes
        or meta["variant"] != "min_nli"
    ):
        raise DataError("Fusion artifact mismatch")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise DataError("Output directory not empty")


    # Load only the partitions required for calibration.

    base = {}

    for name in ("fusion_fit", "risk_calibration"):

        base[name] = read_scores(

            fusion_dir / f"base_{name}.csv",

            frames[name],

            ["p_cheap", "p_fused"]

        )

        probabilities(base[name].p_cheap)

        if name == "risk_calibration":
            optional_probabilities(base[name].p_fused)

            missing_count = int(
                base[name].p_fused.isna().sum()
            )

            expected_count = meta.get(
                "missing_nli_rows", {}
            ).get(name, 0)

            if missing_count != expected_count:
                raise DataError(
                    "Unexpected missing calibration scores"
                )

        else:
            probabilities(base[name].p_fused)


    # Prevent source leakage.

    if (
        set(base["fusion_fit"].source_id)
        & set(base["risk_calibration"].source_id)
    ):
        raise DataError("Source leakage detected")


    # Attach only risk-calibration labels.

    calibration = base["risk_calibration"].merge(

        frames["risk_calibration"][KEYS + ["y"]],

        on=KEYS,

        validate="one_to_one"

    )

    tau = float(meta["tau_val"])

    cutoffs = meta["online_cutoffs_policy_val"]

    expected = online_cutoffs(

        pd.concat([

            base["fusion_fit"].p_cheap,

            calibration.p_cheap

        ]),

        tau

    )

    for key, value in expected.items():

        if value is None:

            if cutoffs[key] is not None:

                raise DataError("Invalid online cutoff")

        elif not np.isclose(

            cutoffs[key],

            value,

            rtol=0,

            atol=1e-12

        ):

            raise DataError("Online cutoff mismatch")


    # Build ALL grids before evaluating calibration labels.

    grids = {}

    for mode in ("batch", "online"):

        grids[mode] = {}

        for budget in BUDGETS:

            fit = final_scores(

                base["fusion_fit"],

                tau,

                budget,

                mode,

                cutoffs

            )

            grids[mode][str(budget)] = (

                grid_from_fit(

                    fit,

                    quantiles

                ).tolist()

            )


    report = {

        "seed": provenance["effective_seed"],

        "delta": DELTA,

        "alphas": list(ALPHAS),

        "quantiles": list(quantiles),

        "tau_val": tau,

        "online_cutoffs": cutoffs,

        "candidate_grids": grids,

        "partition_sha256": hashes,

        "fusion_summary_sha256":
            sha256(summary_path),

        "fusion_model_sha256":
            sha256(fusion_dir / "fusion.joblib"),

        "base_score_sha256": {

            name: sha256(
                fusion_dir / f"base_{name}.csv"
            )

            for name in base

        },

        "risk_statement": (
            "Paper-method row-level CP bounds; "
            "not unconditional or simultaneous guarantees."
        ),

        "modes": {}

    }

    records = []

    traces = []


    # Calibrate every budget and risk target.

    for mode in ("batch", "online"):

        report["modes"][mode] = {}

        for budget in BUDGETS:

            scores = final_scores(

                calibration,

                tau,

                budget,

                mode,

                cutoffs

            )

            report["modes"][mode][str(budget)] = {}

            for alpha in ALPHAS:

                result = fixed_sequence(

                    scores,

                    calibration.y.to_numpy(),

                    grids[mode][str(budget)],

                    alpha

                )

                report["modes"][mode][str(budget)][
                    f"{alpha:.2f}"
                ] = result

                key = {

                    "mode": mode,

                    "budget": budget,

                    "alpha": alpha

                }

                selected = result["selected"]

                records.append({

                    **key,

                    "status": result["status"],

                    "threshold": result["threshold"],

                    "accepted":
                        selected["accepted"]
                        if selected else 0,

                    "errors":
                        selected["errors"]
                        if selected else 0,

                    "coverage":
                        selected["coverage"]
                        if selected else 0.0,

                    "empirical_risk":
                        selected["empirical_risk"]
                        if selected else None,

                    "upper_bound":
                        selected["upper_bound"]
                        if selected else None,

                    "tested_count":
                        result["tested_count"]

                })

                traces.extend(

                    {**key, **row}

                    for row in result["trace"]

                )


    # Save thresholds and full testing history.

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with tempfile.TemporaryDirectory(

        prefix=".risk-",

        dir=output_dir.parent

    ) as tmp:

        stage = Path(tmp) / "complete"

        stage.mkdir()

        write_json(

            stage / "thresholds.json",

            report

        )

        pd.DataFrame(records).to_csv(

            stage / "calibration_results.csv",

            index=False

        )

        pd.DataFrame(traces).to_csv(

            stage / "fst_trace.csv",

            index=False

        )

        if output_dir.exists():

            output_dir.rmdir()

        stage.rename(output_dir)

    return report


# ------------------------------------------------
# 6. Command-line execution
# ------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--data-dir",

        type=Path,

        default=Path("data/processed/seed42")

    )

    parser.add_argument(

        "--fusion-dir",

        type=Path,

        default=Path("artifacts/fusion/seed42")

    )

    parser.add_argument(

        "--output-dir",

        type=Path,

        default=Path("artifacts/risk/seed42")

    )

    parser.add_argument(

        "--quantiles",

        nargs="+",

        type=float,

        required=True,

        help="Approved Fusion-Fit quantiles"

    )

    args = parser.parse_args()

    run(

        args.data_dir,

        args.fusion_dir,

        args.output_dir,

        args.quantiles

    )

    results = pd.read_csv(

        args.output_dir / "calibration_results.csv"

    )

    print(results.to_string(index=False))


if __name__ == "__main__":

    main()