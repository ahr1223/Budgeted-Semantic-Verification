import argparse
import json
import time

from pathlib import Path

import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

from .cheap import load_scorer
from .data import DataError
from .fusion import read_scores

from .nli import (
    NLIVerifier,
    chunk_context,
    eligible_sentences
)

from .prepare import write_json
from .routing import BUDGETS, route_mask
from .train_cheap import load_processed


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir", type=Path,
        default=Path("data/processed/seed42")
    )

    parser.add_argument(
        "--cheap-dir", type=Path,
        default=Path("artifacts/models/cheap/seed42/y")
    )

    parser.add_argument(
        "--fusion-dir", type=Path,
        default=Path("artifacts/fusion/seed42")
    )

    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/latency/seed42")
    )

    parser.add_argument(
        "--gpu", action="store_true"
    )

    args = parser.parse_args()

    frames, provenance, hashes = load_processed(
        args.data_dir
    )

    test = frames["test"]

    seed = provenance["effective_seed"]

    meta = json.loads(
        (args.fusion_dir / "summary.json").read_text(
            encoding="utf-8"
        )
    )

    if meta["partition_sha256"] != hashes:
        raise DataError("Dataset mismatch")

    cm = json.loads(
        (args.cheap_dir / "metrics.json").read_text(
            encoding="utf-8"
        )
    )

    if cm["dataset_partition_sha256"] != hashes:
        raise DataError("Cheap model dataset mismatch")

    base = read_scores(

        args.fusion_dir / "base_test.csv",

        test,

        ["p_cheap"]

    )

    scorer = load_scorer(

        args.cheap_dir / "cheap_scorer.joblib"

    )


    # CPU latency: 50 single queries

    sample = test.sample(

        n=min(50, len(test)),

        random_state=seed

    )

    queries = list(

        sample[
            ["context", "response", "task_type"]
        ].itertuples(index=False, name=None)

    )

    times = []

    with threadpool_limits(limits=1):

        for query in queries[:5]:

            scorer.score_one(*query)

        for query in queries:

            start = time.perf_counter()

            scorer.score_one(*query)

            times.append(

                1000 * (time.perf_counter() - start)

            )

    args.output_dir.mkdir(
        parents=True, exist_ok=True
    )

    write_json(

        args.output_dir / "cpu_latency.json",

        {

            "queries": len(times),

            "threads": 1,

            "mean_ms": float(np.mean(times)),

            "median_ms": float(np.median(times)),

            "p95_ms": float(np.percentile(times, 95))

        }

    )

    if not args.gpu:
        return


    # GPU-stage latency: actual inference, no cache

    verifier = NLIVerifier(
        meta["nli_settings"]["revision"]
    )

    if verifier.settings != meta["nli_settings"]:
        raise DataError(
            "GPU/software configuration differs from cached run"
        )

    def pairs_for(frame):

        return [

            (chunk, sentence)

            for context, response

            in frame[["context", "response"]]
            .itertuples(index=False, name=None)

            for sentence in eligible_sentences(response)

            for chunk in chunk_context(context)

        ]


    # Warm-up

    verifier.predict_pairs(

        pairs_for(test.iloc[:4])

    )

    verifier.torch.cuda.synchronize()

    rows = []

    for budget in BUDGETS:

        mask = route_mask(

            base.p_cheap,

            base.id,

            meta["tau_val"],

            budget

        )

        chosen = test.iloc[
            np.flatnonzero(mask)
        ]

        pair_count = 0

        verifier.torch.cuda.synchronize()

        start = time.perf_counter()

        for i in range(0, len(chosen), 16):

            pairs = pairs_for(
                chosen.iloc[i:i + 16]
            )

            pair_count += len(pairs)

            verifier.predict_pairs(pairs)

        verifier.torch.cuda.synchronize()

        ms = (

            1000 * (time.perf_counter() - start)

            if len(chosen)

            else 0.0

        )

        rows.append({

            "budget": budget,

            "routed_rows": len(chosen),

            "pair_count": pair_count,

            "gpu_stage_ms_per_test_row":
                ms / len(test),

            "gpu_stage_ms_per_routed_row":
                ms / len(chosen)
                if len(chosen) else None,

            "gpu": verifier.gpu

        })

        print(rows[-1], flush=True)

    pd.DataFrame(rows).to_csv(

        args.output_dir / "gpu_latency.csv",

        index=False

    )


if __name__ == "__main__":

    main()