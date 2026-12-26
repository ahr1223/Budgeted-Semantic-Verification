import tempfile
import unittest

from pathlib import Path

import numpy as np
import pandas as pd

from bsv.data import DataError

from bsv.fusion import (
    fit_fusion,
    fusion_matrix,
    read_scores
)

from bsv.routing import (
    choose_tau,
    route_mask,
    combine_scores,
    online_cutoffs,
    route_one
)


class RoutingTests(unittest.TestCase):

    def test_tau(self):

        tau, f1 = choose_tau(

            [0, 0, 1, 1],

            [0.1, 0.2, 0.6, 0.9]

        )

        self.assertAlmostEqual(tau, 0.6)

        self.assertEqual(f1, 1.0)


    def test_exact_budget(self):

        p = np.array([
            0.04, 0.3, 0.5, 0.31, 0.9
        ])

        ids = list("abcde")

        mask = route_mask(
            p, ids, 0.3, 40
        )

        self.assertEqual(

            mask.tolist(),

            [False, True, False, True, False]

        )

        self.assertEqual(

            route_mask(p, ids, 0.3, 0).sum(),

            0

        )

        self.assertEqual(

            route_mask(p, ids, 0.3, 100).sum(),

            5

        )


    def test_entropy_random_and_tie(self):

        p = [0.3, 0.5, 0.2, 0.8, 0.99]

        ids = list("abcde")

        self.assertEqual(

            route_mask(
                p, ids, 0.3, 20, "entropy"
            ).tolist(),

            [False, True, False, False, False]

        )

        np.testing.assert_array_equal(

            route_mask(
                p, ids, 0.3, 40, "random", 42
            ),

            route_mask(
                p, ids, 0.3, 40, "random", 42
            )

        )

        self.assertEqual(

            route_mask(

                [0.4, 0.4, 0.4, 0.4, 0.4],

                list("edcba"),

                0.3,

                20

            ).tolist(),

            [False, False, False, False, True]

        )


    def test_combine_and_online(self):

        result = combine_scores(

            [0.1, 0.8],

            [0.9, 0.2],

            [False, True]

        )

        np.testing.assert_allclose(

            result,

            [0.1, 0.2]

        )

        cutoffs = online_cutoffs(

            [0.1, 0.3, 0.5, 0.9],

            0.3

        )

        self.assertFalse(

            route_one(0.3, 0.3, 0, cutoffs)

        )

        self.assertTrue(

            route_one(0.9, 0.3, 100, cutoffs)

        )


class FusionTests(unittest.TestCase):

    def test_fit_only_fusion(self):

        frame = pd.DataFrame({

            "id": list("abcd"),

            "partition": ["fusion_fit"] * 4,

            "p_cheap": [0.1, 0.3, 0.7, 0.9],

            "nli_risk": [0.2, 0.1, 0.8, 0.9],

            "y": [0, 0, 1, 1]

        })

        model, tau, f1 = fit_fusion(frame)

        p = model.predict_proba(

            fusion_matrix(frame)

        )[:, 1]

        self.assertTrue(

            ((p >= 0) & (p <= 1)).all()

        )

        with self.assertRaises(DataError):

            fit_fusion(

                frame.assign(partition="test")

            )


    def test_wrong_id_rejected(self):

        frame = pd.DataFrame({

            "id": ["r1"],

            "source_id": ["s1"],

            "partition": ["fusion_fit"],

            "p_cheap": [0.2]

        })

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / "score.csv"

            frame.assign(id="r2").to_csv(

                path,

                index=False

            )

            with self.assertRaises(DataError):

                read_scores(

                    path,

                    frame,

                    ["p_cheap"]

                )


if __name__ == "__main__":

    unittest.main()