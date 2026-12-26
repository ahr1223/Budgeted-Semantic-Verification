import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DataError
from .fusion import read_scores
from .prepare import sha256, write_json
from .routing import route_mask, combine_scores
from .train_cheap import load_processed


def command(module, *args):
    subprocess.run(
        [sys.executable, "-m", module, *map(str, args)],
        check=True,
    )


def complete(path, files):
    return all((path / f).is_file() for f in files)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/RAGTruth/dataset"),
    )

    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("data/cache/nli.sqlite"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/multiseed"),
    )

    args = parser.parse_args()

    risk42 = json.loads(
        Path(
            "artifacts/risk/seed42/thresholds.json"
        ).read_text(encoding="utf-8")
    )

    nli42 = json.loads(
        Path(
            "artifacts/nli/seed42/run_config.json"
        ).read_text(encoding="utf-8")
    )

    grid = risk42["quantiles"]
    revision = nli42["settings"]["revision"]

    rows = []
    test_hash = None

    for seed in range(42, 47):

        print(f"\n{'=' * 50}")
        print(f"Running seed {seed}")
        print(f"{'=' * 50}", flush=True)

        d = Path(f"data/processed/seed{seed}")
        c = Path(f"artifacts/models/cheap/seed{seed}/y")
        n = Path(f"artifacts/nli/seed{seed}")
        f = Path(f"artifacts/fusion/seed{seed}")
        r = Path(f"artifacts/risk/seed{seed}")

        # Phase 1: Source-disjoint data split
        if not complete(d, [
            "provenance.json",
            "test.jsonl",
            "source_manifest.csv",
        ]):
            command(
                "bsv.prepare",
                "--raw-dir", args.raw_dir,
                "--seed", seed,
                "--output-dir", d,
            )

        # Phase 2: Train and calibrate cheap scorer
        if not complete(c, [
            "metrics.json",
            "cheap_scorer.joblib",
            "scores_test.csv",
        ]):
            command(
                "bsv.train_cheap",
                "--data-dir", d,
                "--output-dir", c,
            )

        # Phase 3: NLI scoring with reusable cache
        if not complete(n, [
            "run_config.json",
            "scores_fusion_fit.csv",
            "scores_risk_calibration.csv",
            "scores_test.csv",
        ]):
            command(
                "bsv.nli",
                "--data-dir", d,
                "--output-dir", n,
                "--cache", args.cache,
                "--revision", revision,
            )

        # Phase 4: Fit routing and fusion
        if not complete(f, [
            "summary.json",
            "fusion.joblib",
            "base_test.csv",
        ]):
            command(
                "bsv.fusion",
                "--data-dir", d,
                "--cheap-dir", c,
                "--nli-dir", n,
                "--output-dir", f,
            )

        # Phase 5: Risk calibration
        if not complete(r, [
            "thresholds.json",
            "calibration_results.csv",
        ]):
            command(
                "bsv.risk_control",
                "--data-dir", d,
                "--fusion-dir", f,
                "--output-dir", r,
                "--quantiles", *grid,
            )

        # Verify official test set remains identical
        frames, provenance, hashes = load_processed(d)

        if provenance["effective_seed"] != seed:
            raise DataError("Seed mismatch")

        if test_hash is None:
            test_hash = hashes["test"]

        if hashes["test"] != test_hash:
            raise DataError("Official test set changed")

        meta = json.loads(
            (f / "summary.json").read_text(
                encoding="utf-8"
            )
        )

        risk = json.loads(
            (r / "thresholds.json").read_text(
                encoding="utf-8"
            )
        )

        if (
            meta["partition_sha256"] != hashes
            or risk["partition_sha256"] != hashes
        ):
            raise DataError("Dataset artifact mismatch")

        if (
            risk["fusion_model_sha256"]
            != sha256(f / "fusion.joblib")

            or risk["fusion_summary_sha256"]
            != sha256(f / "summary.json")
        ):
            raise DataError("Risk gate mismatch")

        if risk["quantiles"] != grid:
            raise DataError(
                "Risk grid changed across seeds"
            )

        if meta["nli_settings"] != nli42["settings"]:
            raise DataError(
                "NLI configuration changed across seeds"
            )

        test = frames["test"]

        base = read_scores(
            f / "base_test.csv",
            test,
            ["p_cheap", "p_fused"],
        )

        # Fixed experimental setting: B=40%, alpha=0.15
        mask = route_mask(
            base.p_cheap,
            base.id,
            meta["tau_val"],
            40,
        )

        scores = combine_scores(
            base.p_cheap,
            base.p_fused,
            mask,
        )

        threshold = risk["modes"]["batch"]["40"]["0.15"][
            "threshold"
        ]

        accepted = (
            scores <= threshold
            if threshold is not None
            else np.zeros(len(scores), dtype=bool)
        )

        count = int(accepted.sum())
        errors = int(test.y.to_numpy()[accepted].sum())

        test_risk = errors / count if count else None

        result = {
            "seed": seed,
            "threshold": threshold,
            "accepted": count,
            "errors": errors,
            "test_risk": test_risk,
            "test_coverage": count / len(scores),
            "nonabstaining_target_met": bool(
                count and test_risk <= 0.15
            ),
        }

        rows.append(result)

        print(result, flush=True)

        # Save after each completed seed
        args.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        pd.DataFrame(rows).to_csv(
            args.output_dir / "five_seeds.csv",
            index=False,
        )

    frame = pd.DataFrame(rows)

    valid = frame.test_risk.dropna()

    summary = {
        "seeds": len(frame),

        "nonabstaining_target_met": int(
            frame.nonabstaining_target_met.sum()
        ),

        "nonabstaining_runs": len(valid),

        "mean_test_risk": (
            float(valid.mean()) if len(valid) else None
        ),

        "sd_test_risk": (
            float(valid.std(ddof=1))
            if len(valid) > 1 else None
        ),

        "mean_test_coverage": float(
            frame.test_coverage.mean()
        ),

        "sd_test_coverage": (
            float(frame.test_coverage.std(ddof=1))
            if len(frame) > 1 else None
        ),
    }

    write_json(
        args.output_dir / "summary.json",
        summary,
    )

    print("\nFinal Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()