import tempfile
import unittest

from pathlib import Path

import numpy as np

from bsv.data import DataError

from bsv.nli import (

    Cache,

    chunk_context,

    eligible_sentences,

    pool_scores,

    score_group

)


class MockVerifier:

    settings = {"version": "mock"}

    def __init__(self):

        self.calls = 0

    def predict_pairs(self, pairs):

        self.calls += 1

        return np.tile(

            [0.8, 0.1, 0.1],

            (len(pairs), 1)

        )


class NLITests(unittest.TestCase):

    def test_chunks(self):

        words = [
            str(i)
            for i in range(400)
        ]

        chunks = chunk_context(
            " ".join(words)
        )

        self.assertEqual(len(chunks), 3)

        self.assertEqual(

            chunks[0].split()[-30:],

            chunks[1].split()[:30]

        )

        self.assertEqual(

            len(chunk_context("word " * 5000)),

            10

        )

        self.assertEqual(

            len(chunk_context("word " * 200)),

            1

        )


    def test_sentences(self):

        result = eligible_sentences(
            "Hi. Evidence supports claim."
        )

        self.assertEqual(

            result,

            ["Evidence supports claim."]

        )

        self.assertEqual(

            len(eligible_sentences(
                "A valid sentence. " * 40
            )),

            30

        )


    def test_pooling(self):

        probabilities = [

            [0.9, 0.05, 0.05],

            [0.2, 0.4, 0.4],

            [0.3, 0.3, 0.4],

            [0.6, 0.2, 0.2]

        ]

        result = pool_scores(
            probabilities, 2, 2
        )

        self.assertAlmostEqual(

            result["nli_risk"],

            0.4

        )

        self.assertEqual(

            result["best_entailment"],

            [0.9, 0.6]

        )

        with self.assertRaises(DataError):

            pool_scores(
                [[0.9, 0.9, 0.9]], 1, 1
            )


    def test_cache_and_missing(self):

        verifier = MockVerifier()

        row = {

            "id": "r1",

            "context": "Evidence supports claim.",

            "response": "Evidence supports claim."

        }

        short = {

            "id": "r2",

            "context": "Evidence supports claim.",

            "response": "Hi."

        }

        with tempfile.TemporaryDirectory() as tmp:

            cache = Cache(

                Path(tmp) / "nli.sqlite"

            )

            result, stats = score_group(

                verifier,

                [row, short],

                cache

            )

            self.assertEqual(stats["new_pairs"], 1)

            self.assertAlmostEqual(

                result["r1"]["nli_risk"],

                0.2

            )

            self.assertIsNone(

                result["r2"]["nli_risk"]

            )

            self.assertEqual(

                result["r2"]["status"],

                "no_eligible_sentence"

            )

            _, stats = score_group(

                verifier,

                [row, short],

                cache

            )

            self.assertEqual(stats["cache_hits"], 2)

            self.assertEqual(verifier.calls, 1)

            changed = {

                **row,

                "response": "Different longer claim."

            }

            _, stats = score_group(

                verifier,

                [changed],

                cache

            )

            self.assertEqual(stats["cache_misses"], 1)

            cache.close()


if __name__ == "__main__":

    unittest.main()