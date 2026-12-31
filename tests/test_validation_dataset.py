"""Synthetic fixtures test metric logic only; they are not real model evidence."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.validate_dataset import (Box, FIELDS, evaluate, match_instances,
                                      read_manifest, totals, write_report)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = []

    def row(self, name, wp, split, label, truth, light="side", material="steel", data=None):
        image = self.root / (name + ".jpg")
        annotation = self.root / (name + ".txt")
        image.write_bytes(data or name.encode())
        annotation.write_text(label, encoding="utf-8")
        self.rows.append(dict(zip(FIELDS, (image.name, annotation.name, wp,
                                            split, material, light, truth))))
        return image

    def manifest(self):
        p = self.root / "manifest.csv"
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        return p

    def baseline(self):
        self.row("train", "001", "train", "", "good")
        self.row("test", "002", "test", "0 .25 .25 .2 .2\n0 .75 .75 .2 .2", "defect")
        self.row("good", "003", "test", "", "good", light="top")

    def test_audit_and_two_granularities(self):
        self.baseline()
        samples = read_manifest(self.manifest())
        # Inject a known prediction list to exercise arithmetic, not a real model.
        scratch = SimpleNamespace(label="scratch", score=.9, box=(.15,.15,.35,.35))
        stain = SimpleNamespace(label="stain", score=.95, box=(.65,.65,.85,.85))
        def predict(image, conf):
            return [scratch, stain] if image == "test" else []
        fake = SimpleNamespace(is_mock=False, predict=predict)
        rows, metrics = evaluate(samples, fake, decode=lambda p: p.stem)
        m = metrics["overall"]
        self.assertEqual((m["images"], m["workpieces"]), (2,2))
        self.assertEqual(m["image_miss_rate"], 0)
        self.assertEqual(m["image_false_reject_rate"], 0)
        self.assertEqual((m["object_tp"], m["object_fp"], m["object_fn"]), (1,1,1))
        self.assertEqual(m["object_miss_rate"], .5)
        self.assertEqual(m["object_precision"], .5)
        self.assertEqual(metrics["per_class"]["scratch"]["labeled"], 2)
        self.assertEqual(metrics["per_class"]["stain"]["fp"], 1)
        top = next(x["metrics"] for x in metrics["strata"]["light"] if x["light"] == "top")
        self.assertEqual(top["good_images"], 1)
        self.assertIsNone(top["image_miss_rate"])
        self.assertIsNone(top["object_precision"])
        # Export and re-open report generated from this test only.
        provenance = dict(model_sha256="synthetic fixture", split="test", confidence=.25, iou=.5)
        out = self.root / "test-report"
        write_report(out, rows, metrics, provenance)
        self.assertEqual(json.loads((out / "report.json").read_text())["overall"]["object_fn"], 1)
        self.assertIn("N/A", (out / "summary.md").read_text())
        with self.assertRaises(FileExistsError):
            write_report(out, rows, metrics, provenance)

    def test_duplicate_predictions_cannot_match_twice(self):
        g = Box("scratch", (.2,.2,.4,.4))
        self.assertEqual(len(match_instances([g], [g,g])), 1)
        self.assertEqual(match_instances([g], [Box("stain",g.xyxy)]), [])

    def test_maximum_cardinality_not_greedy(self):
        g1, g2 = Box("scratch", (0,0,.6,.6)), Box("scratch", (.3,0,.9,.6))
        p1, p2 = Box("scratch", (.15,0,.75,.6)), Box("scratch", (0,0,.4,.6))
        self.assertEqual(len(match_instances([g1,g2],[p1,p2])),2)

    def test_grouped_workpiece_counts(self):
        self.row("train", "1", "train", "", "good")
        self.row("one", "2", "test", "0 .5 .5 .5 .5", "defect")
        self.row("two", "2", "test", "0 .5 .5 .5 .5", "defect", light="top")
        fake = SimpleNamespace(is_mock=False, predict=lambda img, conf: [
            SimpleNamespace(label="scratch", score=.9, box=(.25,.25,.75,.75))] if img == "one" else [])
        rows, _ = evaluate(read_manifest(self.manifest()), fake, decode=lambda p:p.stem)
        m = totals(rows)
        self.assertEqual((m["images"], m["workpieces"]), (2,1))
        self.assertEqual((m["image_fn"],m["part_fn"],m["part_tp"]), (1,0,1))

    def test_same_part_leakage(self):
        self.baseline()
        self.row("test2", "001", "test", "", "good")
        with self.assertRaisesRegex(ValueError,"crosses splits"):
            read_manifest(self.manifest())

    def test_exact_duplicate_leakage(self):
        self.baseline()
        self.row("test2", "004", "test", "", "good", data=b"train")
        with self.assertRaisesRegex(ValueError,"identical image"):
            read_manifest(self.manifest())

    def test_explicit_good_labels_and_missing_files(self):
        self.baseline()
        self.row("bad-good", "004", "test", "0 .5 .5 .2 .2", "good")
        with self.assertRaisesRegex(ValueError,"truth disagrees"):
            read_manifest(self.manifest())
        self.rows.pop()
        (self.root / "good.txt").unlink()
        with self.assertRaisesRegex(ValueError,"missing/distinct"):
            read_manifest(self.manifest())

    def test_missing_train_and_invalid_labels_rejected(self):
        self.row("test", "1", "test", "", "good")
        with self.assertRaisesRegex(ValueError,"actual training workpieces"):
            read_manifest(self.manifest())
        self.row("train", "2", "train", "4 .5 .5 .2 .2", "defect")
        with self.assertRaisesRegex(ValueError,"unknown class"):
            read_manifest(self.manifest())

    def test_refuses_mock_and_decode_failure(self):
        self.baseline()
        samples = read_manifest(self.manifest())
        with self.assertRaisesRegex(ValueError,"Mock"):
            evaluate(samples, SimpleNamespace(is_mock=True))
        with self.assertRaisesRegex(ValueError,"Cannot decode"):
            evaluate(samples, SimpleNamespace(is_mock=False), decode=lambda p: None)


if __name__ == "__main__":
    unittest.main()
