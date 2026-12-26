import re

import numpy as np
import pandas as pd

from .data import DataError, INPUT_COLUMNS, TASKS


FEATURE_NAMES = (
    "response_words",
    "context_words",
    "response_chars",
    "context_chars",
    "response_context_word_ratio",
    "sentence_count",
    "sentence_mean_words",
    "sentence_max_words",
    "sentence_std_words",
    "sentence_min_words",
    "jaccard",
    "unigram_recall",
    "bigram_recall",
    "trigram_recall",
    "number_mentions",
    "unsupported_number_mentions",
    "unsupported_number_ratio",
    "capitalized_mentions",
    "unsupported_capitalized_mentions",
    "unsupported_capitalized_ratio",
    "task_qa",
    "task_summary",
    "task_data2txt",
)

WORD = re.compile(r"[^\W_]+", re.UNICODE)

SENTENCE_BREAK = re.compile(
    r"(?<=[.!?])\s+|\n+"
)

NUMBER = re.compile(
    r"(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?(?:\s*%)?(?!\w)"
)


def word_tokens(text):
    return [
        word.casefold()
        for word in WORD.findall(text)
    ]


def split_sentences(text):
    return [
        sentence.strip()
        for sentence in SENTENCE_BREAK.split(text.strip())
        if WORD.search(sentence)
    ]


def ngrams(tokens, n):
    return {
        tuple(tokens[i:i+n])
        for i in range(max(0, len(tokens)-n+1))
    }


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def numbers(text):
    return [
        re.sub(r"[,\s]", "", match.group())
        for match in NUMBER.finditer(text)
    ]


def capitalized_entities(text):

    entities = []

    for sentence in split_sentences(text):

        matches = list(WORD.finditer(sentence))
        run = []
        start_idx = 0

        def finish():

            if run and (len(run) > 1 or start_idx != 0):
                entities.append(
                    " ".join(word.casefold() for word in run)
                )

            run.clear()

        for i, match in enumerate(matches):

            token = match.group()

            capitalized = (
                token[0].isupper()
                and any(c.isalpha() for c in token)
            )

            if not capitalized:
                finish()
                continue

            if run and not sentence[
                matches[i-1].end():match.start()
            ].isspace():
                finish()

            if not run:
                start_idx = i

            run.append(token)

        finish()

    return entities


def extract_evidence(context, response, task):

    if not isinstance(context, str) or not context.strip():
        raise DataError("Context must be a nonempty string")

    if not isinstance(response, str):
        raise DataError("Response must be a string")

    if task not in TASKS:
        raise DataError(f"Unknown task: {task}")

    ct = word_tokens(context)
    rt = word_tokens(response)

    cset = set(ct)
    rset = set(rt)

    sentences = split_sentences(response)

    lengths = [
        len(word_tokens(sentence))
        for sentence in sentences
    ]

    recalls = []

    for n in (1, 2, 3):

        response_ngrams = ngrams(rt, n)
        context_ngrams = ngrams(ct, n)

        recalls.append(
            ratio(
                len(response_ngrams & context_ngrams),
                len(response_ngrams)
            )
        )

    response_numbers = numbers(response)
    context_numbers = set(numbers(context))

    unsupported_num = sum(
        number not in context_numbers
        for number in response_numbers
    )

    entity_mentions = capitalized_entities(response)

    normalized_context = " " + " ".join(ct) + " "

    unsupported_ent = sum(
        f" {entity} " not in normalized_context
        for entity in entity_mentions
    )

    features = np.array([

        len(rt),
        len(ct),
        len(response),
        len(context),

        len(rt) / max(len(ct), 1),

        len(sentences),
        np.mean(lengths) if lengths else 0.0,
        max(lengths, default=0),
        np.std(lengths, ddof=0) if lengths else 0.0,
        min(lengths, default=0),

        ratio(
            len(rset & cset),
            len(rset | cset)
        ),

        *recalls,

        len(response_numbers),
        unsupported_num,
        ratio(unsupported_num, len(response_numbers)),

        len(entity_mentions),
        unsupported_ent,
        ratio(unsupported_ent, len(entity_mentions)),

        int(task == "QA"),
        int(task == "Summary"),
        int(task == "Data2txt"),

    ], dtype=np.float64)

    if features.shape != (23,):
        raise DataError("Expected exactly 23 features")

    if not np.isfinite(features).all():
        raise DataError("Invalid evidence features")

    return features


def evidence_matrix(frame):

    missing = set(INPUT_COLUMNS) - set(frame.columns)

    if missing:
        raise DataError(
            f"Missing predictor inputs: {sorted(missing)}"
        )

    if frame.empty:
        return np.empty((0, len(FEATURE_NAMES)))

    selected = frame.loc[:, list(INPUT_COLUMNS)]

    return np.vstack([
        extract_evidence(context, response, task)
        for context, response, task
        in selected.itertuples(index=False, name=None)
    ])