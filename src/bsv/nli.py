import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .features import split_sentences, word_tokens
from .data import DataError, PARTITIONS
from .prepare import write_json
from .train_cheap import load_processed


MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

BATCH_SIZE = 64
MAX_LENGTH = 512
CHUNK_WORDS = 200
OVERLAP = 30
MAX_CHUNKS = 10
MAX_SENTENCES = 30
MIN_TOKENS = 3

CACHE_VERSION = "bsv-nli-v1"


# -------------------------------------------------
# 1. Context chunking
# -------------------------------------------------

def chunk_context(context):

    words = context.split()

    chunks = []

    for start in range(
        0,
        len(words),
        CHUNK_WORDS - OVERLAP
    ):

        chunk = " ".join(
            words[start:start + CHUNK_WORDS]
        )

        chunks.append(chunk)

        if len(chunks) == MAX_CHUNKS:
            break

        if start + CHUNK_WORDS >= len(words):
            break

    return chunks


# -------------------------------------------------
# 2. Response sentence extraction
# -------------------------------------------------

def eligible_sentences(response):

    return [

        sentence

        for sentence in split_sentences(response)

        if len(word_tokens(sentence)) >= MIN_TOKENS

    ][:MAX_SENTENCES]


# -------------------------------------------------
# 3. Paper's max-min risk calculation
# -------------------------------------------------

def pool_scores(pair_probs, k, m):

    # k = number of response sentences
    # m = number of context chunks
    #
    # Pair ordering:
    # sentence first, chunk second
    #
    # Probability columns:
    # entailment, neutral, contradiction

    probs = np.asarray(
        pair_probs,
        dtype=np.float64
    )

    if k <= 0 or m <= 0:
        raise DataError("Invalid sentence/chunk count")

    if probs.shape != (k * m, 3):
        raise DataError("Invalid NLI probability shape")

    if not np.isfinite(probs).all():
        raise DataError("Non-finite NLI probabilities")

    if np.any(probs < 0) or np.any(probs > 1):
        raise DataError("Invalid NLI probability")

    if not np.allclose(
        probs.sum(axis=1),
        1,
        atol=1e-5
    ):
        raise DataError("Probabilities must sum to one")


    # Shape: sentences × chunks × classes

    matrix = probs.reshape(k, m, 3)


    # For every sentence, select maximum entailment
    # across all context chunks.

    best_entailment = matrix[:, :, 0].max(axis=1)


    # Minimum of best entailment scores

    risk = 1 - best_entailment.min()

    return {

        "status": "ok",

        "nli_risk": float(risk),

        "sentence_count": k,

        "chunk_count": m,

        "pair_count": k * m,

        "best_entailment": best_entailment.tolist(),

        "pair_probabilities": matrix.tolist()

    }


# -------------------------------------------------
# 4. Load DeBERTa-v3 model
# -------------------------------------------------

class NLIVerifier:

    def __init__(self, revision="main"):

        import torch
        import transformers

        from huggingface_hub import model_info

        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification
        )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU required. Select T4 in Colab."
            )

        self.torch = torch

        self.device = torch.device("cuda:0")

        self.gpu = torch.cuda.get_device_name(0)

        self.revision = model_info(
            MODEL,
            revision=revision
        ).sha

        if not self.revision:
            raise RuntimeError(
                "Could not resolve model revision"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL,
            revision=self.revision,
            trust_remote_code=False
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                MODEL,
                revision=self.revision,
                torch_dtype=torch.float16,
                use_safetensors=True,
                trust_remote_code=False
            )
            .to(self.device)
            .eval()
        )


        # Read label IDs from the actual model
        # configuration instead of assuming their order.

        labels = {

            str(label).lower(): int(index)

            for index, label

            in self.model.config.id2label.items()

        }

        if set(labels) != {
            "entailment",
            "neutral",
            "contradiction"
        }:
            raise DataError(
                f"Unexpected model labels: {labels}"
            )

        self.order = [

            labels["entailment"],

            labels["neutral"],

            labels["contradiction"]

        ]

        self.settings = {

            "version": CACHE_VERSION,

            "model": MODEL,

            "revision": self.revision,

            "torch": str(torch.__version__),

            "transformers": transformers.__version__,

            "gpu": self.gpu,

            "dtype": "float16",

            "batch_size": BATCH_SIZE,

            "max_length": MAX_LENGTH,

            "chunk_words": CHUNK_WORDS,

            "overlap": OVERLAP,

            "max_chunks": MAX_CHUNKS,

            "max_sentences": MAX_SENTENCES,

            "min_tokens": MIN_TOKENS,

            "truncation": "longest_first"

        }

        print("GPU:", self.gpu)
        print("Model revision:", self.revision)


    # ---------------------------------------------
    # 5. Batch inference
    # ---------------------------------------------

    def predict_pairs(self, pairs):

        batches = []

        with self.torch.inference_mode():

            for start in range(
                0,
                len(pairs),
                BATCH_SIZE
            ):

                batch = pairs[
                    start:start + BATCH_SIZE
                ]

                premises = [
                    pair[0] for pair in batch
                ]

                hypotheses = [
                    pair[1] for pair in batch
                ]

                encoded = self.tokenizer(

                    premises,

                    hypotheses,

                    padding=True,

                    truncation="longest_first",

                    max_length=MAX_LENGTH,

                    return_tensors="pt"

                )

                encoded = {

                    key: value.to(self.device)

                    for key, value in encoded.items()

                }

                logits = self.model(
                    **encoded
                ).logits.float()

                probabilities = self.torch.softmax(
                    logits,
                    dim=-1
                )

                batches.append(

                    probabilities[:, self.order]
                    .cpu()
                    .numpy()

                )

        if not batches:
            return np.empty((0, 3))

        return np.concatenate(
            batches,
            axis=0
        )

    # -------------------------------------------------
# 6. Content-based cache fingerprint
# -------------------------------------------------

def fingerprint(settings, row):

    data = [

        settings,

        str(row["id"]),

        row["context"],

        row["response"]

    ]

    return hashlib.sha256(

        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False
        ).encode("utf-8")

    ).hexdigest()


# -------------------------------------------------
# 7. SQLite score cache
# -------------------------------------------------

class Cache:

    def __init__(self, path):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.db = sqlite3.connect(path)

        self.db.execute("""

            CREATE TABLE IF NOT EXISTS nli (

                key TEXT PRIMARY KEY,

                result TEXT NOT NULL

            )

        """)

        self.db.commit()


    def get(self, key):

        result = self.db.execute(

            "SELECT result FROM nli WHERE key=?",

            (key,)

        ).fetchone()

        return json.loads(result[0]) if result else None


    def put_many(self, entries):

        with self.db:

            self.db.executemany(

                "INSERT OR REPLACE INTO nli VALUES (?, ?)",

                [

                    (
                        key,
                        json.dumps(
                            result,
                            allow_nan=False
                        )
                    )

                    for key, result in entries

                ]

            )


    def close(self):

        self.db.close()


# -------------------------------------------------
# 8. Score multiple responses
# -------------------------------------------------

def score_group(verifier, rows, cache):

    results = {}

    pending = []

    pairs = []

    misses = 0

    for row in rows:

        rid = str(row["id"])

        key = fingerprint(
            verifier.settings,
            row
        )

        cached = cache.get(key)


        # Reuse cached NLI score

        if cached is not None:

            results[rid] = cached

            continue

        misses += 1

        chunks = chunk_context(
            row["context"]
        )

        sentences = eligible_sentences(
            row["response"]
        )


        # Do not invent scores for invalid evidence

        if not chunks or not sentences:

            status = (
                "no_context"
                if not chunks
                else "no_eligible_sentence"
            )

            result = {

                "status": status,

                "nli_risk": None,

                "pair_count": 0,

                "sentence_count": len(sentences),

                "chunk_count": len(chunks),

                "best_entailment": [],

                "pair_probabilities": []

            }

            results[rid] = result

            pending.append(

                (
                    rid,
                    key,
                    None,
                    len(sentences),
                    len(chunks)
                )

            )

        else:

            offset = len(pairs)

            pairs.extend(

                (chunk, sentence)

                for sentence in sentences

                for chunk in chunks

            )

            pending.append(

                (
                    rid,
                    key,
                    offset,
                    len(sentences),
                    len(chunks)
                )

            )


    # Run actual GPU inference

    start = time.perf_counter()

    probabilities = (

        verifier.predict_pairs(pairs)

        if pairs

        else np.empty((0, 3))

    )

    elapsed = time.perf_counter() - start

    if probabilities.shape != (len(pairs), 3):
        raise DataError(
            "Unexpected number of model predictions"
        )


    # Aggregate NLI scores response by response

    entries = []

    for rid, key, offset, k, m in pending:

        if offset is not None:

            results[rid] = pool_scores(

                probabilities[offset:offset + k*m],

                k,

                m

            )

        entries.append(
            (key, results[rid])
        )


    # Save completed results

    cache.put_many(entries)

    return results, {

        "cache_hits": len(rows) - misses,

        "cache_misses": misses,

        "new_pairs": len(pairs),

        "inference_seconds": elapsed if pairs else 0.0

    }
# -------------------------------------------------
# 9. Main execution pipeline
# -------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--data-dir",

        type=Path,

        default=Path("data/processed/seed42")

    )

    parser.add_argument(

        "--cache",

        type=Path,

        default=Path("data/cache/nli.sqlite")

    )

    parser.add_argument(

        "--output-dir",

        type=Path,

        default=Path("artifacts/nli/seed42")

    )

    parser.add_argument(

        "--revision",

        default="main"

    )

    parser.add_argument(

        "--partitions",

        nargs="+",

        choices=PARTITIONS,

        default=[

            "fusion_fit",

            "risk_calibration",

            "test"

        ]

    )

    parser.add_argument(

        "--limit",

        type=int,

        default=None

    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    if len(set(args.partitions)) != len(args.partitions):
        parser.error("Duplicate partition")

    if (
        args.limit is not None
        and args.output_dir == Path("artifacts/nli/seed42")
    ):
        parser.error(
            "Use a separate output directory for smoke tests"
        )


    # Validate Phase 1 dataset partitions

    frames, provenance, hashes = load_processed(
        args.data_dir
    )


    # Load NLI model on GPU

    verifier = NLIVerifier(args.revision)

    run_config = {

        "settings": verifier.settings,

        "seed": provenance["effective_seed"],

        "partitions": args.partitions,

        "limit": args.limit,

        "partition_sha256": {

            name: hashes[name]

            for name in args.partitions

        }

    }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    config_path = args.output_dir / "run_config.json"

    if config_path.exists():

        previous = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if previous != run_config:

            raise DataError(
                "Run configuration differs. "
                "Use a new output directory."
            )

    else:

        if any(args.output_dir.iterdir()):

            raise DataError(
                "Output directory already contains files"
            )

        write_json(config_path, run_config)


    # Open SQLite cache

    cache = Cache(args.cache)

    report = {}

    try:

        for name in args.partitions:

            frame = frames[name]

            if args.limit is not None:

                frame = frame.head(args.limit)

            rows = frame[

                [

                    "id",

                    "source_id",

                    "partition",

                    "context",

                    "response"

                ]

            ].to_dict("records")

            output = []

            totals = {

                "cache_hits": 0,

                "cache_misses": 0,

                "new_pairs": 0,

                "inference_seconds": 0.0

            }


            # Group responses to batch their NLI pairs

            for i in range(0, len(rows), 16):

                group = rows[i:i + 16]

                scored, stats = score_group(

                    verifier,

                    group,

                    cache

                )

                for key, value in stats.items():

                    totals[key] += value

                for row in group:

                    result = scored[str(row["id"])]

                    output.append({

                        "id": row["id"],

                        "source_id": row["source_id"],

                        "partition": name,

                        "nli_status": result["status"],

                        "nli_risk": result["nli_risk"],

                        "sentence_count":
                            result["sentence_count"],

                        "chunk_count":
                            result["chunk_count"],

                        "pair_count":
                            result["pair_count"]

                    })

                print(

                    f"{name}: "
                    f"{min(i+16, len(rows))}/{len(rows)}",

                    flush=True

                )


            # Save scores atomically

            scored_frame = pd.DataFrame(output)

            temp_path = args.output_dir / (
                f"scores_{name}.csv.tmp"
            )

            scored_frame.to_csv(
                temp_path,
                index=False
            )

            temp_path.replace(

                args.output_dir / f"scores_{name}.csv"

            )


            # Save actual inference statistics

            report[name] = {

                **totals,

                "rows": len(output),

                "status_counts":

                    scored_frame.nli_status

                    .value_counts()

                    .to_dict(),

                "total_pairs": int(

                    scored_frame.pair_count.sum()

                )

            }

            write_json(

                args.output_dir / "summary.json",

                report

            )

    finally:

        cache.close()

    print(json.dumps(report, indent=2))


if __name__ == "__main__":

    main()