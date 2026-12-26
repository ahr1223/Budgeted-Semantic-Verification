import contextlib
import io
import json
import tempfile
import unittest

from pathlib import Path

from bsv.data import DataError, PARTITIONS
from bsv.prepare import run as prepare
from bsv.train_cheap import load_processed, run

from test_data import fixture


class PipelineTests(unittest.TestCase):

    def create_data(self, base):

        responses, sources, spec = fixture()

        for raw in responses:

            raw["response"] = (
                "Unsupported 999 invented."
                if raw["labels"]
                else "Grounded answer 42."
            )

        config = {

            **spec.__dict__,

            "expected_total_rows": 54,

            "expected_total_sources": 27,

            "expected_official_test_rows": 6,

            "expected_official_test_sources": 3,

            "paper_reference": {}

        }

        raw = base / "raw"
        processed = base / "processed"

        raw.mkdir()

        for name, records in [

            ("response.jsonl", responses),

            ("source_info.jsonl", sources)

        ]:

            (raw / name).write_text(

                "".join(
                    json.dumps(record) + "\n"
                    for record in records
                ),

                encoding="utf-8"
            )

        with contextlib.redirect_stdout(io.StringIO()):

            prepare(raw, processed, config, seed=42)

        return processed

    def test_end_to_end_training(self):

        with tempfile.TemporaryDirectory() as temp:

            base = Path(temp)

            data = self.create_data(base)

            output = base / "model"

            summary = run(data, output)

            self.assertEqual(
                summary["evidence_features"], 23
            )

            self.assertEqual(
                set(summary["diagnostic_metrics"]),
                {"fusion_fit"}
            )

            self.assertTrue(
                (output / "cheap_scorer.joblib").exists()
            )

            self.assertTrue(
                (output / "metrics.json").exists()
            )

            for name in PARTITIONS:

                self.assertTrue(
                    (output / f"scores_{name}.csv").exists()
                )

            with self.assertRaises(DataError):

                run(data, output)

    def test_manifest_tampering(self):

        with tempfile.TemporaryDirectory() as temp:

            data = self.create_data(Path(temp))

            path = data / "source_manifest.csv"

            lines = path.read_text().splitlines()

            path.write_text(
                "\n".join(lines[:-1]) + "\n"
            )

            with self.assertRaises(DataError):

                load_processed(data)


if __name__ == "__main__":
    unittest.main()