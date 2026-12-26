"""RAGTruth loading, labels, evidence extraction and source-level partitions."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split

TASKS = ("QA", "Summary", "Data2txt")
PARTITIONS = ("model_fit", "policy_fit", "fusion_fit", "risk_calibration", "test")
INPUT_COLUMNS = ("context", "response", "task_type")


class DataError(ValueError):
    """Invalid data or split; never silently drop or repair evidence."""


@dataclass(frozen=True)
class SplitSpec:
    model_fit_sources: int = 1760
    policy_fit_sources: int = 377
    policy_val_sources: int = 378
    fusion_fit_sources: int = 95
    risk_calibration_sources: int = 283
    seed: int = 42

    def __post_init__(self):
        counts = (self.model_fit_sources, self.policy_fit_sources, self.policy_val_sources,
                  self.fusion_fit_sources, self.risk_calibration_sources)
        if any(type(n) is not int or n < 1 for n in counts):
            raise DataError("Split sizes must be positive integers")
        if self.fusion_fit_sources + self.risk_calibration_sources != self.policy_val_sources:
            raise DataError("Fusion-fit and risk-calibration must sum to Policy-Val")


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as file:
        for lineno, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{lineno}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise DataError(f"{path}:{lineno}: expected a JSON object")
            records.append(value)
    if not records:
        raise DataError(f"{path}: empty dataset")
    return records


def require_id(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataError(f"Missing or non-string {field}: {value!r}")
    return value


def make_labels(spans: object) -> tuple[int, int]:
    """Missing implicit_true means False; only explicitly True is ignored."""
    if not isinstance(spans, list) or not all(isinstance(span, dict) for span in spans):
        raise DataError("labels must be a list of annotated span objects")
    for span in spans:
        if "implicit_true" in span and type(span["implicit_true"]) is not bool:
            raise DataError("implicit_true must be a boolean when present")
    return int(bool(spans)), int(any(span.get("implicit_true", False) is not True for span in spans))


def extract_context(source: dict) -> tuple[str, str | None]:
    """Proposed deterministic linearization; never use prompt/labels as evidence."""
    task, info = source.get("task_type"), source.get("source_info")
    question = None
    if task == "QA":
        if not isinstance(info, dict):
            raise DataError("QA source_info must be an object")
        context, question = info.get("passages"), info.get("question")
        if not isinstance(question, str):
            raise DataError("QA source must contain a string question")
    elif task == "Summary":
        context = info
    elif task == "Data2txt":
        if not isinstance(info, dict):
            raise DataError("Data2txt source_info must be an object")
        # Preserve raw key order; retain field names, nested values and reviews.
        context = json.dumps(info, ensure_ascii=False, separators=(", ", ": "))
    else:
        raise DataError(f"Unknown task_type: {task!r}")
    if not isinstance(context, str) or not context.strip():
        raise DataError(f"Missing context for source {source.get('source_id')!r}")
    return context, question


def normalize_records(responses: Iterable[dict], sources: Iterable[dict]) -> tuple[pd.DataFrame, dict]:
    """Validate the many-to-one join, filter good rows and keep metadata separate."""
    source_index: dict[str, dict] = {}
    for source in sources:
        sid = require_id(source.get("source_id"), "source_id")
        if sid in source_index:
            raise DataError(f"Duplicate source_id: {sid}")
        context, question = extract_context(source)
        source_index[sid] = {
            "task_type": source["task_type"], "context": context,
            "question": question, "source": source.get("source")
        }

    seen_ids: set[str] = set()
    quality_counts: Counter = Counter()
    official_source_split: dict[str, str] = {}
    rows = []
    for raw in responses:
        rid = require_id(raw.get("id"), "response id")
        sid = require_id(raw.get("source_id"), "source_id")
        if rid in seen_ids:
            raise DataError(f"Duplicate response id: {rid}")
        seen_ids.add(rid)
        if sid not in source_index:
            raise DataError(f"Response {rid} references missing source {sid}")
        split = raw.get("split")
        if split not in {"train", "test"}:
            raise DataError(f"Unknown official split for response {rid}: {split!r}")
        if sid in official_source_split and official_source_split[sid] != split:
            raise DataError(f"Official train/test source overlap: {sid}")
        official_source_split[sid] = split
        quality = raw.get("quality")
        if not isinstance(quality, str) or not quality:
            raise DataError(f"Missing quality field: {rid}")
        quality_counts[quality] += 1
        if quality != "good":
            continue
        response = raw.get("response")
        if not isinstance(response, str) or not isinstance(raw.get("model"), str):
            raise DataError(f"Response text/model is missing or invalid: {rid}")
        y, strict = make_labels(raw.get("labels"))
        rows.append({
            "id": rid, "source_id": sid, "official_split": split,
            "model": raw["model"], **source_index[sid], "response": response,
            "y": y, "y_strict": strict
        })

    if not rows:
        raise DataError("No good-quality responses")
    frame = pd.DataFrame(rows)
    audit = {
        "raw_responses": len(seen_ids), "raw_sources": len(source_index),
        "quality_counts": dict(sorted(quality_counts.items())),
        "retained_rows": len(frame), "retained_sources": int(frame.source_id.nunique()),
        "empty_response_rows": int(frame.response.str.strip().eq("").sum()),
        "empty_context_rows": int(frame.context.str.strip().eq("").sum())
    }
    return frame, audit


def partition_sources(frame: pd.DataFrame, spec: SplitSpec) -> pd.DataFrame:
    """Return one row per source; no response labels used to construct splits."""
    required = {"source_id", "task_type", "official_split"}
    if not required.issubset(frame.columns):
        raise DataError(f"Missing source metadata columns: {required - set(frame.columns)}")
    for sid, group in frame.groupby("source_id", sort=False):
        if group.official_split.nunique(dropna=False) != 1:
            raise DataError(f"Official train/test source overlap: {sid}")
        if group.task_type.nunique(dropna=False) != 1:
            raise DataError(f"Inconsistent task_type for source: {sid}")

    sources = frame[list(sorted(required))].drop_duplicates().sort_values("source_id").reset_index(drop=True)
    if sources.source_id.isna().any() or not sources.task_type.isin(TASKS).all():
        raise DataError("Invalid source ID or task")
    if not sources.official_split.isin(["train", "test"]).all():
        raise DataError("Invalid official split")
    train = sources[sources.official_split.eq("train")]
    test = sources[sources.official_split.eq("test")]
    expected = spec.model_fit_sources + spec.policy_fit_sources + spec.policy_val_sources
    if len(train) != expected:
        raise DataError(f"Expected {expected} train sources, got {len(train)}; check dataset version/filter")
    if test.empty:
        raise DataError("Official test split is empty")

    fit, remaining = train_test_split(
        train, train_size=spec.model_fit_sources,
        random_state=spec.seed, stratify=train.task_type)
    policy_fit, policy_val = train_test_split(
        remaining, train_size=spec.policy_fit_sources,
        random_state=spec.seed, stratify=remaining.task_type)
    # Paper specifies task-stratification for the first split but not the 25/75
    # inner split, so the latter is a seeded source-only random split.
    fusion, risk = train_test_split(
        policy_val, train_size=spec.fusion_fit_sources,
        random_state=spec.seed)
    mapping = pd.concat([
        part.assign(partition=name) for name, part in zip(PARTITIONS, [fit, policy_fit, fusion, risk, test])
    ], ignore_index=True).sort_values("source_id").reset_index(drop=True)
    return mapping


def validate_partitions(frame: pd.DataFrame, spec: SplitSpec) -> None:
    """Explicit failure checks (not Python assert, which -O can disable)."""
    if frame.id.duplicated().any():
        raise DataError("Duplicate response IDs after partition assignment")
    if set(frame.partition.unique()) != set(PARTITIONS):
        raise DataError("Missing or unexpected partition")
    overlap = frame.groupby("source_id").partition.nunique()
    if (overlap != 1).any():
        raise DataError("Source leakage between partitions")
    if not frame.official_split.eq("test").equals(frame.partition.eq("test")):
        raise DataError("Official test membership changed")
    target = dict(zip(PARTITIONS[:4], [
        spec.model_fit_sources, spec.policy_fit_sources,
        spec.fusion_fit_sources, spec.risk_calibration_sources]))
    for name, count in target.items():
        actual = frame.loc[frame.partition.eq(name), "source_id"].nunique()
        if actual != count:
            raise DataError(f"{name}: expected {count} sources, got {actual}")
    if not frame.y.isin([0,1]).all() or not frame.y_strict.isin([0,1]).all():
        raise DataError("Nonbinary labels")
    if (frame.y_strict > frame.y).any():
        raise DataError("Strict label inconsistent with primary label")


def assign_partitions(frame: pd.DataFrame, spec: SplitSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    mapping = partition_sources(frame, spec)
    result = frame.merge(mapping[["source_id", "partition"]], on="source_id", how="left", validate="many_to_one")
    if result.partition.isna().any() or len(result) != len(frame):
        raise DataError("Some responses were lost during partition assignment")
    validate_partitions(result, spec)
    return result.sort_values("id").reset_index(drop=True), mapping


def summarize(frame: pd.DataFrame) -> dict:
    groups = {name: frame[frame.partition.eq(name)] for name in PARTITIONS}
    groups["policy_val"] = frame[frame.partition.isin(["fusion_fit", "risk_calibration"])]
    groups["total"] = frame
    return {
        name: {
            "rows": len(part),
            "sources": int(part.source_id.nunique()),
            "positive_count": int(part.y.sum()),
            "positive_percent": round(100 * float(part.y.mean()), 2),
            "strict_positive_count": int(part.y_strict.sum()),
            "strict_positive_percent": round(100 * float(part.y_strict.mean()), 2),
            "task_rows": {str(k): int(v) for k, v in part.task_type.value_counts().sort_index().items()}
        } for name, part in groups.items()
    }
