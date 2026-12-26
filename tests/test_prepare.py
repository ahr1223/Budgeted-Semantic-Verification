import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from bsv.data import DataError, PARTITIONS, read_jsonl
from bsv.prepare import run
from test_data import fixture


class PrepareTests(unittest.TestCase):
    def test_end_to_end_with_fixture(self):
        responses, sources, spec = fixture()
        config = {
            **spec.__dict__,
            "expected_total_rows": 54,
            "expected_total_sources": 27,
            "expected_official_test_rows": 6,
            "expected_official_test_sources": 3,
            "paper_reference": {}
        }
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp) / "raw", Path(tmp) / "out"
            raw.mkdir()
            for name, records in (("response.jsonl", responses), ("source_info.jsonl", sources)):
                (raw / name).write_text("".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                report = run(raw, out, config, seed=42)
            self.assertEqual(report["summary"]["total"]["rows"], 54)
            self.assertEqual(report["source_overlap"], 0)
            self.assertEqual(sum(len(read_jsonl(out / (p + ".jsonl"))) for p in PARTITIONS), 54)
            for required in ("source_manifest.csv", "response_manifest.csv", "split_summary.json", "provenance.json"):
                self.assertTrue((out / required).is_file())
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(DataError, "not empty"):
                run(raw, out, config, seed=42)
