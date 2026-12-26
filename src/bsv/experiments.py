import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef
)

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cheap import log_odds
from .data import DataError
from .fusion import load_inputs, read_scores
from .nli import Cache, fingerprint, pool_scores
from .prepare import sha256, write_json

from .routing import (
    BUDGETS,
    route_mask,
    combine_scores,
    choose_tau,
    probabilities
)

from .train_cheap import load_processed


KEYS = ["id", "source_id", "partition"]

VARIANTS = (
    "cheap",
    "nli_min",
    "nli_multi",
    "fusion_min",
    "fusion_mean",
    "fusion_multi"
)

SIGNALS = [
    "nli_risk",
    "nli_mean",
    "unsupported_frac",
    "mean_contradiction"
]


def nli_signals(result):

    if result["status"] != "ok":
        raise DataError("Missing NLI cache result")

    k = result["sentence_count"]
    m = result["chunk_count"]

    matrix = np.asarray(
        result["pair_probabilities"],
        dtype=float
    )

    if matrix.shape != (k, m, 3):
        raise DataError("Invalid NLI cache matrix")

    valid = pool_scores(
        matrix.reshape(-1, 3), k, m
    )

    if not np.isclose(
        valid["nli_risk"],
        result["nli_risk"],
        atol=1e-8
    ):
        raise DataError("Cache NLI risk mismatch")

    best = matrix[:, :, 0].max(axis=1)

    indices = matrix[:, :, 0].argmax(axis=1)

    return {
        "nli_risk": float(1 - best.min()),
        "nli_mean": float(1 - best.mean()),
        "unsupported_frac": float((best < 0.5).mean()),
        "mean_contradiction": float(
            matrix[np.arange(k), indices, 2].mean()
        )
    }


def matrix(frame, variant):

    p = log_odds(frame.p_cheap.to_numpy())

    if variant == "fusion_min":
        return np.column_stack([
            p, frame.nli_risk
        ])

    if variant == "fusion_mean":
        return np.column_stack([
            p, frame.nli_mean
        ])

    if variant == "nli_multi":
        return frame[SIGNALS].to_numpy()

    if variant == "fusion_multi":
        return np.column_stack([
            p, frame[SIGNALS].to_numpy()
        ])

    raise DataError("Unknown learned variant")


def fit_variant(frame, variant, seed):

    if set(frame.y.unique()) != {0, 1}:
        raise DataError("Both classes required")

    model = make_pipeline(

        StandardScaler(),

        LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=seed
        )

    )

    model.fit(
        matrix(frame, variant),
        frame.y
    )

    if model[-1].n_iter_.max() >= model[-1].max_iter:
        raise DataError("Fusion did not converge")

    return model


def predict_variant(frame, variant, model=None):

    if variant == "cheap":
        return probabilities(frame.p_cheap)

    if variant == "nli_min":
        return probabilities(frame.nli_risk)

    return model.predict_proba(
        matrix(frame, variant)
    )[:, 1]


def metrics(y, p, cutoff=0.5):

    y = np.asarray(y)
    p = probabilities(p)

    pred = p >= cutoff

    return {
        "auroc": float(roc_auc_score(y, p))
                 if len(np.unique(y)) == 2 else np.nan,

        "brier": float(brier_score_loss(y, p)),

        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),

        "mcc": float(
            matthews_corrcoef(y, pred)
        )
    }


def policy_val_oof(frame, variant, seed):

    if variant in ("cheap", "nli_min"):
        return predict_variant(frame, variant)

    out = np.full(len(frame), np.nan)

    splitter = GroupKFold(n_splits=5)

    for train, val in splitter.split(
        frame,
        frame.y,
        groups=frame.source_id
    ):

        fit = frame.iloc[train]
        hold = frame.iloc[val]

        if set(fit.source_id) & set(hold.source_id):
            raise DataError("OOF source leakage")

        model = fit_variant(fit, variant, seed)

        out[val] = predict_variant(
            hold, variant, model
        )

    return probabilities(out)


def cluster_bootstrap(
    y, cheap, routed, source_ids,
    n_boot=1000, seed=42
):

    y, cheap, routed, source_ids = map(
        np.asarray,
        (y, cheap, routed, source_ids)
    )

    groups = [
        np.flatnonzero(source_ids == sid)
        for sid in np.unique(source_ids)
    ]

    rng = np.random.default_rng(seed)

    values = []

    for _ in range(n_boot):

        idx = np.concatenate([

            groups[i]

            for i in rng.integers(
                0, len(groups), len(groups)
            )

        ])

        if len(np.unique(y[idx])) != 2:
            continue

        delta = (

            roc_auc_score(y[idx], routed[idx])

            - roc_auc_score(y[idx], cheap[idx])

        )

        values.append(delta)

    if not values:
        raise DataError("No valid bootstrap samples")

    v = np.asarray(values)

    return {

        "sources": len(groups),

        "requested": n_boot,

        "valid": len(v),

        "observed_delta": float(

            roc_auc_score(y, routed)
            - roc_auc_score(y, cheap)

        ),

        "ci95_low": float(np.percentile(v, 2.5)),

        "ci95_high": float(np.percentile(v, 97.5)),

        "one_sided_bootstrap_tail_plus_one": float(
            (1 + (v <= 0).sum()) / (len(v) + 1)
        )
    }


def risk_coverage(y, p):

    p = probabilities(p)

    order = np.argsort(p, kind="stable")

    sorted_p = p[order]
    sorted_y = np.asarray(y)[order]

    n = np.arange(1, len(p) + 1)

    # Do not split identical-score ties.

    keep = np.r_[
        sorted_p[1:] != sorted_p[:-1],
        True
    ]

    coverage = n[keep] / len(p)

    risk = np.cumsum(sorted_y)[keep] / n[keep]

    return coverage, risk

def prepare_frames(
    data_dir,
    cheap_dir,
    nli_dir,
    cache_path,
    fusion_dir,
    risk_dir
):

    raw, provenance, hashes = load_processed(data_dir)

    inputs, _, _, nli_meta = load_inputs(
        data_dir, cheap_dir, nli_dir
    )

    summary = json.loads(
        (fusion_dir / "summary.json").read_text(
            encoding="utf-8"
        )
    )

    risk = json.loads(
        (risk_dir / "thresholds.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        summary["partition_sha256"] != hashes
        or risk["partition_sha256"] != hashes
    ):
        raise DataError("Dataset mismatch")

    if risk["fusion_summary_sha256"] != sha256(
        fusion_dir / "summary.json"
    ):
        raise DataError("Risk threshold artifact mismatch")

    if risk["fusion_model_sha256"] != sha256(
        fusion_dir / "fusion.joblib"
    ):
        raise DataError("Fusion model changed")

    if (
        risk["tau_val"] != summary["tau_val"]
        or risk["online_cutoffs"]
        != summary["online_cutoffs_policy_val"]
    ):
        raise DataError("Frozen routing policy mismatch")

    for name in ("fusion_fit", "risk_calibration"):

        if risk["base_score_sha256"][name] != sha256(
            fusion_dir / f"base_{name}.csv"
        ):
            raise DataError("Calibrated scores changed")

    if not cache_path.is_file():
        raise DataError("NLI SQLite cache missing")

    cache = Cache(cache_path)

    frames = {}

    try:

        for name in (
            "fusion_fit",
            "risk_calibration",
            "test"
        ):

            frame = raw[name].merge(

                inputs[name].drop(
                    columns="y",
                    errors="ignore"
                ),

                on=KEYS,

                validate="one_to_one"

            )

            signals = []

            for row in frame[
                ["id", "context", "response"]
            ].to_dict("records"):

                key = fingerprint(
                    nli_meta["settings"], row
                )

                result = cache.get(key)

                if result is None:
                    raise DataError(
                        f"Missing NLI cache: {row['id']}"
                    )

                signals.append(
                    nli_signals(result)
                )

            features = pd.DataFrame(signals)

            if not np.allclose(
                frame.nli_risk,
                features.nli_risk,
                atol=1e-8
            ):
                raise DataError("NLI score mismatch")

            for column in SIGNALS[1:]:

                frame[column] = (
                    features[column].to_numpy()
                )

            saved = read_scores(

                fusion_dir / f"base_{name}.csv",

                frame,

                ["p_cheap", "p_fused"]

            )

            if not np.allclose(
                frame.p_cheap,
                saved.p_cheap,
                atol=1e-10
            ):
                raise DataError("Cheap score mismatch")

            frame["p_fused"] = (
                saved.p_fused.to_numpy()
            )

            frames[name] = frame

    finally:

        cache.close()

    return (
        frames,
        summary,
        risk,
        provenance["effective_seed"]
    )


def run(
    data_dir,
    cheap_dir,
    nli_dir,
    cache_path,
    fusion_dir,
    risk_dir,
    out,
    latency=None
):

    frames, summary, risk, seed = prepare_frames(

        data_dir,
        cheap_dir,
        nli_dir,
        cache_path,
        fusion_dir,
        risk_dir

    )

    fit = frames["fusion_fit"]
    test = frames["test"]

    val = pd.concat([

        fit,

        frames["risk_calibration"]

    ], ignore_index=True)

    tau = summary["tau_val"]

    bundle = joblib.load(
        fusion_dir / "fusion.joblib"
    )

    if bundle["tau_val"] != tau:
        raise DataError("Fusion threshold mismatch")


    # Keep primary Min-NLI fusion frozen.

    models = {
        "fusion_min": bundle["model"]
    }

    for variant in (

        "nli_multi",

        "fusion_mean",

        "fusion_multi"

    ):

        models[variant] = fit_variant(
            fit, variant, seed
        )

    test_scores = {

        v: predict_variant(
            test, v, models.get(v)
        )

        for v in VARIANTS

    }

    for name in frames:

        predicted = predict_variant(

            frames[name],

            "fusion_min",

            models["fusion_min"]

        )

        if not np.allclose(
            predicted,
            frames[name].p_fused,
            atol=1e-8
        ):
            raise DataError("Saved fusion score mismatch")

    y = test.y.to_numpy()


    # ---------------------------------------------
    # TABLE II: Fusion comparison
    # ---------------------------------------------

    table2 = []

    for variant in VARIANTS:

        val_metrics = metrics(

            val.y,

            policy_val_oof(val, variant, seed)

        )

        test_metrics = metrics(

            y,

            test_scores[variant]

        )

        table2.append({

            "variant": variant,

            "val_auroc": val_metrics["auroc"],

            "val_brier": val_metrics["brier"],

            "test_auroc": test_metrics["auroc"],

            "test_brier": test_metrics["brier"]

        })


    # ---------------------------------------------
    # TABLE III: Budgeted routing
    # ---------------------------------------------

    p = test_scores["cheap"]

    fused = test_scores["fusion_min"]

    nli = test_scores["nli_multi"]

    ids = test.id

    table3 = []

    random_rows = []

    budget_scores = {}

    for budget in BUDGETS:

        scores = {}

        for router in ("uncertainty", "entropy"):

            mask = route_mask(

                p, ids, tau, budget, router, seed

            )

            scores[router] = combine_scores(

                p, fused, mask

            )

        budget_scores[budget] = scores["uncertainty"]

        u = metrics(y, scores["uncertainty"], tau)

        e = metrics(y, scores["entropy"], tau)

        local = []

        for random_seed in range(50):

            mask = route_mask(

                p,

                ids,

                tau,

                budget,

                "random",

                random_seed

            )

            row = {

                "budget": budget,

                "random_seed": random_seed,

                **metrics(

                    y,

                    combine_scores(p, fused, mask),

                    tau

                )

            }

            local.append(row)

            random_rows.append(row)

        row = {

            "budget": budget,

            **{

                f"uncertainty_{k}": v
                for k, v in u.items()

            },

            **{

                f"entropy_{k}": v
                for k, v in e.items()

            }

        }

        for metric in ("auroc", "f1", "mcc"):

            values = [

                r[metric]

                for r in local

            ]

            row[f"random_{metric}_mean"] = float(
                np.mean(values)
            )

            row[f"random_{metric}_sd"] = float(
                np.std(values, ddof=1)
            )

        table3.append(row)

    t3 = pd.DataFrame(table3)

    if latency:

        measured = pd.read_csv(latency)

        t3 = t3.merge(

            measured[
                ["budget", "gpu_stage_ms_per_test_row"]
            ],

            on="budget",

            how="left",

            validate="one_to_one"

        )

    else:

        t3["gpu_stage_ms_per_test_row"] = np.nan


    # Standalone NLI classification threshold:
    # choose using Fusion-Fit, not Test.

    nli_tau, _ = choose_tau(

        fit.y,

        predict_variant(
            fit, "nli_multi", models["nli_multi"]
        )

    )

    standalone = {

        **metrics(y, nli, nli_tau),

        "classification_threshold": nli_tau

    }


    # ---------------------------------------------
    # TABLE IV: Frozen risk thresholds
    # ---------------------------------------------

    table4 = []

    for budget in BUDGETS:

        for alpha in risk["alphas"]:

            rule = risk["modes"]["batch"][
                str(budget)
            ][f"{alpha:.2f}"]

            threshold = rule["threshold"]

            cal = rule["selected"]

            accepted = (

                budget_scores[budget] <= threshold

                if threshold is not None

                else np.zeros(len(y), dtype=bool)

            )

            n = int(accepted.sum())

            k = int(y[accepted].sum())

            table4.append({

                "budget": budget,

                "alpha": alpha,

                "threshold": threshold,

                "cal_ucb":
                    cal["upper_bound"] if cal else None,

                "cal_coverage":
                    cal["coverage"] if cal else 0.0,

                "test_accepted": n,

                "test_errors": k,

                "test_coverage": n / len(y),

                "test_risk": k / n if n else None,

                "status":
                    "abstain"
                    if threshold is None
                    else "evaluated",

                "observed_target_met":
                    bool(k / n <= alpha) if n else None

            })


    # ---------------------------------------------
    # TABLE V: Task, LLM and strict labels
    # ---------------------------------------------

    table5 = []

    def subgroup(name, mask, labels):

        z = np.asarray(labels)[mask]

        row = {

            "slice": name,

            "n": len(z),

            "positive_percent":
                100 * float(z.mean())

        }

        methods = {

            "cheap": p,

            "nli": nli,

            "b40": budget_scores[40],

            "full": fused

        }

        for key, values in methods.items():

            row[key] = (

                float(roc_auc_score(z, values[mask]))

                if len(np.unique(z)) == 2

                else np.nan

            )

        table5.append(row)

    for task in sorted(test.task_type.unique()):

        subgroup(

            task,

            test.task_type.eq(task).to_numpy(),

            y

        )

    for llm in sorted(test.model.unique()):

        subgroup(

            llm,

            test.model.eq(llm).to_numpy(),

            y

        )

    subgroup(

        "strict_all",

        np.ones(len(test), dtype=bool),

        test.y_strict.to_numpy()

    )


    # ---------------------------------------------
    # Cluster bootstrap: 1,000 source-level samples
    # ---------------------------------------------

    bootstrap = cluster_bootstrap(

        y,

        p,

        budget_scores[40],

        test.source_id,

        1000,

        seed

    )


    # ---------------------------------------------
    # Save experimental outputs
    # ---------------------------------------------

    if out.exists() and any(out.iterdir()):
        raise DataError("Output directory not empty")

    out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(table2).to_csv(
        out / "table_ii.csv", index=False
    )

    t3.to_csv(
        out / "table_iii.csv", index=False
    )

    pd.DataFrame(random_rows).to_csv(
        out / "random_50_seeds.csv", index=False
    )

    pd.DataFrame(table4).to_csv(
        out / "table_iv.csv", index=False
    )

    pd.DataFrame(table5).to_csv(
        out / "table_v.csv", index=False
    )

    write_json(
        out / "standalone_nli.json",
        standalone
    )

    write_json(
        out / "bootstrap.json",
        bootstrap
    )

    joblib.dump(

        models,

        out / "comparison_models.joblib",

        compress=3

    )

    write_json(

        out / "protocol.json",

        {

            "seed": seed,

            "tau": tau,

            "random_seeds": list(range(50)),

            "oof": "Retrospective source-grouped Policy-Val OOF",

            "strict": "Same frozen model evaluated with y_strict",

            "f1_mcc": "Fixed cheap tau_val for budgeted methods"

        }

    )

    plot_figures(

        out,

        t3,

        y,

        {

            "Cheap": p,

            "NLI only": nli,

            "B=20%": budget_scores[20],

            "B=40%": budget_scores[40],

            "Full": fused

        }

    )

    return bootstrap
def plot_figures(out, t3, y, curves):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt


    # Figure 2: Budget vs AUROC, F1 and MCC

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4)
    )

    for ax, metric in zip(
        axes, ("auroc", "f1", "mcc")
    ):

        x = t3.budget.to_numpy()

        mean = t3[
            f"random_{metric}_mean"
        ].to_numpy()

        sd = t3[
            f"random_{metric}_sd"
        ].to_numpy()

        ax.plot(
            x,
            t3[f"uncertainty_{metric}"],
            "o-",
            label="Uncertainty"
        )

        ax.plot(
            x,
            t3[f"entropy_{metric}"],
            "s--",
            label="Entropy"
        )

        ax.plot(
            x,
            mean,
            "^-",
            label="Random mean"
        )

        ax.fill_between(
            x,
            mean - sd,
            mean + sd,
            alpha=0.15
        )

        ax.set(
            xlabel="Verifier budget (%)",
            ylabel=metric.upper()
        )

        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        out / "figure_2.png",
        dpi=240
    )

    plt.close(fig)


    # Figure 3: Selective risk-coverage curve

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    for name, p in curves.items():

        coverage, risk = risk_coverage(y, p)

        ax.plot(
            coverage,
            risk,
            label=name
        )

    for alpha in (0.10, 0.15):

        ax.axhline(
            alpha,
            linestyle="--",
            label=f"Target {alpha:.2f}"
        )

    ax.set(

        xlabel="Coverage",

        ylabel="Selective hallucination risk",

        xlim=(0, 1)

    )

    ax.grid(alpha=0.2)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        out / "figure_3.png",
        dpi=240
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    paths = [

        ("data-dir", "data/processed/seed42"),

        ("cheap-dir", "artifacts/models/cheap/seed42/y"),

        ("nli-dir", "artifacts/nli/seed42"),

        ("cache", "data/cache/nli.sqlite"),

        ("fusion-dir", "artifacts/fusion/seed42"),

        ("risk-dir", "artifacts/risk/seed42"),

        ("output-dir", "artifacts/experiments/seed42")

    ]

    for flag, default in paths:

        parser.add_argument(

            "--" + flag,

            type=Path,

            default=Path(default)

        )

    parser.add_argument(

        "--latency-file",

        type=Path,

        default=None

    )

    args = parser.parse_args()

    report = run(

        args.data_dir,

        args.cheap_dir,

        args.nli_dir,

        args.cache,

        args.fusion_dir,

        args.risk_dir,

        args.output_dir,

        args.latency_file

    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":

    main()