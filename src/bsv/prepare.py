"""CLI: build and validate Phase 1 artifacts. No modeling or test tuning."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
import tempfile

import pandas as pd
import sklearn

from .data import DataError, PARTITIONS, SplitSpec, assign_partitions, normalize_records, read_jsonl, summarize


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_paper(summary: dict, reference: dict) -> list[dict]:
    comparisons = []
    for name, expected in reference.items():
        for metric, value in expected.items():
            actual = summary[name][metric]
            comparisons.append({"partition": name, "metric": metric, "paper": value,
                                "observed": actual, "difference": round(actual - value, 6)})
    return comparisons


def check_dataset_contract(summary: dict, config: dict) -> None:
    actual = {
        "expected_total_rows": summary["total"]["rows"],
        "expected_total_sources": summary["total"]["sources"],
        "expected_official_test_rows": summary["test"]["rows"],
        "expected_official_test_sources": summary["test"]["sources"]
    }
    failures = {key: {"expected": config[key], "observed": observed}
                for key, observed in actual.items() if observed != config[key]}
    if failures:
        raise DataError(f"Dataset count mismatch (no rows changed): {json.dumps(failures)}")


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(raw_dir: Path, output_dir: Path, config: dict, seed: int) -> dict:
    response_path = raw_dir / "response.jsonl"
    source_path = raw_dir / "source_info.jsonl"
    spec = SplitSpec(**{k: config[k] for k in (
        "model_fit_sources", "policy_fit_sources", "policy_val_sources",
        "fusion_fit_sources", "risk_calibration_sources")}, seed=seed)
    frame, audit = normalize_records(read_jsonl(response_path), read_jsonl(source_path))
    result, manifest = assign_partitions(frame, spec)
    summary = summarize(result)
    compare = compare_paper(summary, config.get("paper_reference", {})) if seed == config["seed"] else []
    report = {
        "seed": seed, "summary": summary, "raw_audit": audit,
        "source_overlap": 0, "official_test_unchanged": True,
        "paper_comparison": compare
    }
    # Report actual numbers before stopping for a contract discrepancy.
    print(json.dumps(report, indent=2))
    check_dataset_contract(summary, config)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise DataError(f"Output directory not empty: {output_dir}; choose a new directory")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Build files in a temporary sibling directory; publish once complete.
    with tempfile.TemporaryDirectory(prefix=".phase1-", dir=output_dir.parent) as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        for name in PARTITIONS:
            result[result.partition.eq(name)].to_json(
                stage / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        manifest.to_csv(stage / "source_manifest.csv", index=False)
        result[["id", "source_id", "task_type", "official_split", "partition"]].to_csv(
            stage / "response_manifest.csv", index=False)
        write_json(stage / "split_summary.json", report)
        if compare:
            pd.DataFrame(compare).to_csv(stage / "paper_comparison.csv", index=False)
        provenance = {
            "raw_sha256": {path.name: sha256(path) for path in (response_path, source_path)},
            "python": platform.python_version(), "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "config": config, "effective_seed": seed,
            "context_representation": "QA passages; Summary source string; Data2txt JSON in source key order",
            "split_algorithm": "lexicographically sorted source IDs; two task-stratified sklearn splits, then source-only 25/75 split"
        }
        write_json(stage / "provenance.json", provenance)
        # An empty directory can be used as destination; never overwrite data.
        if output_dir.exists():
            output_dir.rmdir()
        stage.rename(output_dir)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/seed42"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.json"))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed = config["seed"] if args.seed is None else args.seed
    try:
        run(args.raw_dir, args.output_dir, config, seed)
    except (DataError, FileNotFoundError) as exc:
        parser.exit(1, f"Phase 1 failed: {exc}\n")


if __name__ == "__main__":
    main()
