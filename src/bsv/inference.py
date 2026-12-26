import json
from pathlib import Path

import joblib
import pandas as pd

from .cheap import load_scorer
from .fusion import fusion_matrix
from .nli import (
    NLIVerifier,
    chunk_context,
    eligible_sentences,
    pool_scores,
)
from .routing import route_one, probabilities
from .prepare import sha256
from .data import DataError


def load_artifacts(root):

    root = Path(root)

    cheap_dir = root / "artifacts/models/cheap/seed42/y"
    fusion_dir = root / "artifacts/fusion/seed42"
    risk_dir = root / "artifacts/risk/seed42"

    summary_path = fusion_dir / "summary.json"
    model_path = fusion_dir / "fusion.joblib"

    cheap = load_scorer(
        cheap_dir / "cheap_scorer.joblib"
    )

    bundle = joblib.load(model_path)

    meta = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    risk = json.loads(
        (risk_dir / "thresholds.json").read_text(
            encoding="utf-8"
        )
    )

    cheap_meta = json.loads(
        (cheap_dir / "metrics.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        risk["fusion_model_sha256"] != sha256(model_path)
        or risk["fusion_summary_sha256"] != sha256(summary_path)
    ):
        raise DataError("Fusion artifact mismatch")

    if (
        meta["partition_sha256"] != risk["partition_sha256"]
        or meta["partition_sha256"]
        != cheap_meta["dataset_partition_sha256"]
        or cheap.label != "y"
        or bundle["tau_val"] != risk["tau_val"]
        or bundle["tau_val"] != meta["tau_val"]
        or bundle["online_cutoffs"] != risk["online_cutoffs"]
        or bundle["online_cutoffs"]
        != meta["online_cutoffs_policy_val"]
    ):
        raise DataError("Dataset or routing policy mismatch")

    return cheap, bundle, meta, risk


def verify(
    context,
    response,
    task,
    budget,
    alpha,
    artifacts,
    get_nli=NLIVerifier,
):

    if not context.strip() or not response.strip():
        raise DataError("Context and response are required.")

    cheap, bundle, meta, risk = artifacts

    p = float(probabilities([
        cheap.score_one(context, response, task)
    ])[0])

    tau = bundle["tau_val"]

    routed = route_one(
        p, tau, budget, bundle["online_cutoffs"]
    )

    rule = risk["modes"]["online"][str(budget)][
        f"{alpha:.2f}"
    ]

    threshold = rule["threshold"]

    result = {
        "cheap_score": p,
        "uncertainty": abs(p - tau),
        "nli_triggered": routed,
        "nli_risk": None,
        "final_score": None if routed else p,
        "threshold": threshold,
        "upper_bound": (
            rule["selected"]["upper_bound"]
            if rule["selected"] else None
        ),
        "accepted": False,
        "reason": "",
    }

    if routed:
        try:

            chunks = chunk_context(context)
            sentences = eligible_sentences(response)

            if not chunks or not sentences:
                result["reason"] = "No eligible NLI evidence."
                return result

            verifier = get_nli(
                meta["nli_settings"]["revision"]
            )

            if verifier.settings != meta["nli_settings"]:
                raise DataError(
                    "NLI runtime differs from calibration."
                )

            pairs = [
                (chunk, sentence)
                for sentence in sentences
                for chunk in chunks
            ]

            pooled = pool_scores(
                verifier.predict_pairs(pairs),
                len(sentences),
                len(chunks),
            )

            nli_risk = pooled["nli_risk"]

            features = pd.DataFrame({
                "p_cheap": [p],
                "nli_risk": [nli_risk],
            })

            fused = bundle["model"].predict_proba(
                fusion_matrix(features)
            )[0, 1]

            result["nli_risk"] = nli_risk
            result["final_score"] = float(
                probabilities([fused])[0]
            )

        except Exception as exc:

            result["reason"] = f"NLI unavailable: {exc}"
            return result

    if threshold is None:

        result["reason"] = (
            "No acceptance threshold passed calibration."
        )

    elif result["final_score"] <= threshold:

        result["accepted"] = True
        result["reason"] = "Final score within threshold."

    else:

        result["reason"] = "Final score exceeds threshold."

    return result