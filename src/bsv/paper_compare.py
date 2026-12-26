import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# Paper Table II reference values
II = {
    "cheap": [.8374, .1617, .8540, .1471],
    "nli_min": [.7176, .2158, .7278, .2032],
    "nli_multi": [.7241, .2107, .7500, .1955],
    "fusion_min": [.8470, .1573, .8606, .1428],
    "fusion_mean": [.8448, .1580, .8591, .1434],
    "fusion_multi": [.8467, .1572, .8608, .1426],
}


# Paper Table III reference values
III = {
    0: [.8540, .6920, .8540, .6920, .8540, .0000, 0.0],
    10: [.8554, .6978, .8563, .6990, .8545, .0006, 22.8],
    20: [.8574, .6993, .8579, .7112, .8555, .0008, 45.7],
    30: [.8597, .7021, .8582, .7052, .8560, .0011, 66.8],
    40: [.8608, .7031, .8599, .7028, .8565, .0015, 87.9],
    60: [.8597, .7028, .8614, .7028, .8578, .0013, 126.2],
    100: [.8609, .7028, .8609, .7028, .8609, .0000, 208.0],
}


# Paper Table IV reference values
IV = {
    (.15, 0): [.1748, .1432, .2442, .0638, .2755],
    (.15, 20): [.1748, .1418, .2466, .0633, .2774],
    (.15, 40): [.1952, .1472, .2774, .0726, .3450],
    (.15, 100): [.2556, .1432, .3035, .0837, .3750],
    (.20, 0): [.2965, .1932, .3829, .1067, .4553],
    (.20, 20): [.3242, .1822, .3995, .1090, .4834],
    (.20, 40): [.3591, .1834, .4072, .1056, .4957],
    (.20, 100): [.3591, .1834, .4072, .1063, .4961],
}


# Paper Table V reference values
V = {
    "Data2txt": [900, 64.3, .8258, .6367, .8254, .8285],

    "QA": [875, 18.3, .8301, .6853, .8329, .8292],

    "Summary": [900, 22.7, .7268, .6984, .7633, .7619],

    "gpt-3.5-turbo-0613": [
        441, 10.4, .8004, .7378, .8256, .8330
    ],

    "gpt-4-0613": [
        450, 9.3, .7644, .6788, .7789, .7760
    ],

    "llama-2-7b-chat": [
        449, 50.3, .7861, .7211, .7879, .7940
    ],

    "llama-2-13b-chat": [
        450, 46.0, .8798, .7997, .8888, .8885
    ],

    "llama-2-70b-chat": [
        449, 38.1, .8427, .7510, .8454, .8459
    ],

    "mistral-7B-instruct": [
        436, 57.6, .8187, .7703, .8368, .8371
    ],

    "strict_all": [
        2675, 33.4, .8512, .7460, .8570, .8572
    ],
}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("artifacts/experiments/seed42"),
    )

    args = parser.parse_args()

    results = []

    tables = {
        "II": (
            II,
            [
                "val_auroc",
                "val_brier",
                "test_auroc",
                "test_brier",
            ],
            ["variant"],
        ),

        "III": (
            III,
            [
                "uncertainty_auroc",
                "uncertainty_f1",
                "entropy_auroc",
                "entropy_f1",
                "random_auroc_mean",
                "random_auroc_sd",
                "gpu_stage_ms_per_test_row",
            ],
            ["budget"],
        ),

        "IV": (
            IV,
            [
                "threshold",
                "cal_ucb",
                "cal_coverage",
                "test_risk",
                "test_coverage",
            ],
            ["alpha", "budget"],
        ),

        "V": (
            V,
            [
                "n",
                "positive_percent",
                "cheap",
                "nli",
                "b40",
                "full",
            ],
            ["slice"],
        ),
    }

    for table, (references, columns, keys) in tables.items():

        path = args.dir / f"table_{table.lower()}.csv"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing experiment file: {path}"
            )

        df = pd.read_csv(path).set_index(keys)

        for key, values in references.items():

            if key not in df.index:
                raise ValueError(
                    f"Missing Table {table} row: {key}"
                )

            row = df.loc[key]

            for metric, paper_value in zip(columns, values):

                if metric == "gpu_stage_ms_per_test_row":
                    observed = row.get(metric, np.nan)
                else:
                    observed = row[metric]

                difference = (
                    observed - paper_value
                    if pd.notna(observed)
                    else np.nan
                )

                results.append({
                    "table": table,
                    "row": str(key),
                    "metric": metric,
                    "paper": paper_value,
                    "observed": observed,
                    "difference": difference,
                })

        if table == "IV":
            for alpha in (.05, .10):
                for budget in (0, 10, 20, 30, 40, 60, 100):

                    observed = df.loc[
                        (alpha, budget), "test_coverage"
                    ]

                    results.append({
                        "table": "IV",
                        "row": str((alpha, budget)),
                        "metric": "test_coverage",
                        "paper": 0.0,
                        "observed": observed,
                        "difference": observed,
                    })

    comparison = pd.DataFrame(results)

    output_path = args.dir / "paper_comparison.csv"

    comparison.to_csv(output_path, index=False)

    print(comparison.to_string(index=False))
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()