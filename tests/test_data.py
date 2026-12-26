import unittest
from copy import deepcopy

import pandas as pd

from bsv.data import (DataError, SplitSpec, assign_partitions, extract_context, make_labels,
                      normalize_records, validate_partitions)


def fixture():
    sources, responses = [], []
    # 24 train sources (8 each task); 3 official test sources.
    for i in range(27):
        task = ["QA", "Summary", "Data2txt"][i % 3]
        info = {"question": "What?", "passages": "The answer is 42."} if task == "QA" else (
            "Article says 42." if task == "Summary" else {"name": "Cafe", "stars": 4})
        sources.append({"source_id": f"s{i:02}", "task_type": task, "source_info": info, "prompt": "not evidence"})
        for j in range(2):
            responses.append({
                "id": f"r{i:02}-{j}", "source_id": f"s{i:02}",
                "model": f"model{j}", "split": "train" if i < 24 else "test",
                "quality": "good", "response": "A response.",
                "labels": [] if j == 0 else [{"text": "response", "implicit_true": i % 2 == 0}]
            })
    # A filtered row, without altering official test membership of others.
    responses.append({**responses[0], "id": "bad", "quality": "truncated"})
    spec = SplitSpec(model_fit_sources=12, policy_fit_sources=6, policy_val_sources=6,
                     fusion_fit_sources=2, risk_calibration_sources=4, seed=42)
    return responses, sources, spec


class DataTests(unittest.TestCase):
    def test_primary_and_strict_labels(self):
        self.assertEqual(make_labels([]), (0, 0))
        self.assertEqual(make_labels([{"implicit_true": True}]), (1, 0))
        self.assertEqual(make_labels([{"implicit_true": True}, {}]), (1, 1))
        self.assertEqual(make_labels([{"implicit_true": False}]), (1, 1))

    def test_bad_label(self):
        for value in [None, {}, [None], [{"implicit_true": "false"}]]:
            with self.subTest(value=value), self.assertRaises(DataError):
                make_labels(value)

    def test_task_context_representations(self):
        r, s, _ = fixture()
        self.assertEqual(extract_context(s[0]), ("The answer is 42.", "What?"))
        self.assertEqual(extract_context(s[1]), ("Article says 42.", None))
        self.assertIn('"stars": 4', extract_context(s[2])[0])
        self.assertNotIn("not evidence", extract_context(s[0])[0])

    def test_empty_context_fails_not_silently_drops(self):
        with self.assertRaisesRegex(DataError, "Missing context"):
            extract_context({"task_type": "QA", "source_info": {"question": "Q", "passages": ""}})

    def test_join_filter_and_strict_subset(self):
        r, s, _ = fixture()
        frame, audit = normalize_records(r, s)
        self.assertEqual(len(frame), 54)
        self.assertEqual(audit["quality_counts"], {"good": 54, "truncated": 1})
        self.assertTrue((frame.y_strict <= frame.y).all())

    def test_leakage_free_and_reproducible(self):
        r, s, spec = fixture()
        frame, _ = normalize_records(r, s)
        assigned, manifest = assign_partitions(frame, spec)
        again, manifest2 = assign_partitions(frame.sample(frac=1, random_state=1), spec)
        pd.testing.assert_frame_equal(manifest, manifest2)
        self.assertEqual(set(assigned.loc[assigned.partition == "test", "id"]),
                         set(frame.loc[frame.official_split == "test", "id"]))
        self.assertEqual(assigned.groupby("source_id").partition.nunique().max(), 1)
        self.assertEqual(len(assigned), len(frame))
        self.assertEqual(set(assigned.id), set(frame.id))
        pd.testing.assert_frame_equal(assigned, again)

    def test_labels_do_not_influence_partition(self):
        r, s, spec = fixture()
        frame, _ = normalize_records(r, s)
        _, manifest = assign_partitions(frame, spec)
        changed = frame.copy()
        changed["y"] = 1 - frame.y
        changed["y_strict"] = changed.y
        _, changed_manifest = assign_partitions(changed, spec)
        pd.testing.assert_frame_equal(manifest, changed_manifest)

    def test_official_train_test_overlap_rejected_before_filter(self):
        r, s, _ = fixture()
        r[-1]["split"] = "test"
        with self.assertRaisesRegex(DataError, "Official train/test source overlap"):
            normalize_records(r, s)

    def test_missing_source_fails(self):
        r, s, _ = fixture()
        r[0]["source_id"] = "not-present"
        with self.assertRaisesRegex(DataError, "missing source"):
            normalize_records(r, s)

    def test_duplicate_source_fails(self):
        r, s, _ = fixture()
        s.append(deepcopy(s[0]))
        with self.assertRaisesRegex(DataError, "Duplicate source_id"):
            normalize_records(r, s)

    def test_duplicate_response_fails(self):
        r, s, _ = fixture()
        r.append(deepcopy(r[0]))
        with self.assertRaisesRegex(DataError, "Duplicate response id"):
            normalize_records(r, s)

    def test_tampered_assignment_fails(self):
        r, s, spec = fixture()
        frame, _ = normalize_records(r, s)
        assigned, _ = assign_partitions(frame, spec)
        idx = assigned.index[assigned.partition.eq("model_fit")][0]
        assigned.loc[idx, "partition"] = "policy_fit"
        with self.assertRaisesRegex(DataError, "leakage"):
            validate_partitions(assigned, spec)

    def test_wrong_official_test_membership_fails(self):
        r, s, spec = fixture()
        frame, _ = normalize_records(r, s)
        assigned, _ = assign_partitions(frame, spec)
        assigned.loc[assigned.partition.eq("test"), "official_split"] = "train"
        with self.assertRaisesRegex(DataError, "membership"):
            validate_partitions(assigned, spec)
