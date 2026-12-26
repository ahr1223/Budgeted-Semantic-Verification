import unittest

import numpy as np
import pandas as pd

from scipy.stats import binom

from bsv.data import DataError

from bsv.risk_control import (

    cp_upper,

    grid_from_fit,

    fixed_sequence,

    final_scores

)


class BoundTests(unittest.TestCase):

    def test_boundary_counts(self):

        self.assertEqual(
            cp_upper(0, 0), 1.0
        )

        self.assertEqual(
            cp_upper(10, 10), 1.0
        )

        self.assertAlmostEqual(

            cp_upper(0, 100),

            1 - 0.05 ** (1 / 100)

        )


    def test_exact_tail(self):

        upper = cp_upper(2, 10)

        self.assertAlmostEqual(

            binom.cdf(2, 10, upper),

            0.05,

            places=10

        )


    def test_invalid_counts(self):

        for k, n in [(3, 2), (-1, 10), (1.5, 10)]:

            with self.assertRaises(DataError):

                cp_upper(k, n)


class FSTTests(unittest.TestCase):

    def test_grid(self):

        grid = grid_from_fit(

            [0.1, 0.2, 0.3],

            [0, 0.5, 1]

        )

        self.assertEqual(

            grid.tolist(),

            [0.1, 0.2, 0.3]

        )

        with self.assertRaises(DataError):

            grid_from_fit(

                [0.1, 0.2],

                [0.5, 0.1]

            )


    def test_abstain_first_failure(self):

        result = fixed_sequence(

            [0.4, 0.5],

            [0, 0],

            [0.1, 0.8],

            0.15

        )

        self.assertEqual(

            result["status"],

            "abstain"

        )

        self.assertIsNone(result["threshold"])

        self.assertEqual(

            result["tested_count"],

            1

        )


    def test_stop_first_failure(self):

        scores = (

            [0.1] * 100

            + [0.2] * 20

            + [0.3] * 1000

        )

        labels = (

            [0] * 100

            + [1] * 20

            + [0] * 1000

        )

        result = fixed_sequence(

            scores,

            labels,

            [0.1, 0.2, 0.3],

            0.10

        )

        self.assertEqual(

            result["threshold"],

            0.1

        )

        self.assertEqual(

            result["tested_count"],

            2

        )

        self.assertFalse(

            result["trace"][-1]["passed"]

        )

        # The later threshold would pass, but FST
        # must not skip the earlier failure.

        self.assertLess(

            cp_upper(20, 1120),

            0.10

        )


    def test_all_pass(self):

        result = fixed_sequence(

            [0.1] * 100 + [0.2] * 100,

            [0] * 200,

            [0.1, 0.2],

            0.15

        )

        self.assertEqual(

            result["threshold"],

            0.2

        )

        self.assertEqual(

            result["selected"]["accepted"],

            200

        )


    def test_online_batch(self):

        frame = pd.DataFrame({

            "id": ["a", "b", "c", "d", "e"],

            "p_cheap": [0.1, 0.42, 0.5, 0.9, 0.8],

            "p_fused": [0.9, 0.1, 0.8, 0.2, 0.3]

        })

        batch = final_scores(

            frame, 0.4, 20, "batch", {"20": 0.1}

        )

        online = final_scores(

            frame, 0.4, 20, "online", {"20": 0.11}

        )

        np.testing.assert_allclose(

            batch,

            [0.1, 0.1, 0.5, 0.9, 0.8]

        )

        np.testing.assert_allclose(

            online,

            [0.1, 0.1, 0.8, 0.9, 0.8]

        )


if __name__ == "__main__":

    unittest.main()