import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from dataprep.database import ProjectDatabase
from dataprep.dataset_tools import build_quality_report, find_duplicate_groups
from dataprep.exporters import export_yolo, plan_split


class Version03Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "images").mkdir()
        self.db = ProjectDatabase(self.root)
        self.rows = []
        # Diverse patterns, plus byte-identical and resized copies.
        for i in range(9):
            im = Image.new("RGB", (100, 80), (20 + i * 18, 90, 210 - i * 10))
            painter = ImageDraw.Draw(im)
            painter.rectangle((5+i*4, 8, 35+i*3, 65), fill=(200-i*7, 10+i*7, 20+i*8))
            if i == 1:
                im = Image.open(self.root / "images" / "0.png").copy()
            elif i == 2:
                im = Image.open(self.root / "images" / "0.png").resize((200, 160))
            filename = f"{i}.png"
            im.save(self.root / "images" / filename)
            image_id = self.db.add_image(filename, "images/" + filename, *im.size)
            self.rows.append(image_id)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_duplicate_candidates_and_split_nonleakage(self):
        info = find_duplicate_groups(self.db.get_images(), self.root)
        self.assertTrue(any(set((self.rows[0], self.rows[1])).issubset(set(g["image_ids"]))
                            for g in info["exact_groups"]))
        group = next(g for g in info["candidate_groups"] if self.rows[0] in g["image_ids"])
        self.assertIn(self.rows[2], group["image_ids"])
        split = plan_split(self.db.get_images(), info["all_groups"], .7, .2, .1, 42)
        self.assertEqual(split[self.rows[0]], split[self.rows[1]])
        self.assertEqual(split[self.rows[1]], split[self.rows[2]])
        self.assertEqual(len(split), 9)

    def test_yolo_export_three_splits_and_manifest(self):
        out = self.root / "out"
        self.assertEqual(export_yolo(self.db, out), 9)
        manifest = json.loads((out / "split_manifest.json").read_text())
        self.assertEqual(sum(manifest["counts_actual"].values()), 9)
        self.assertIn("test: images/test", (out / "dataset.yaml").read_text())
        self.assertEqual(len(list((out / "images").rglob("*.png"))), 9)
        self.assertEqual(len(list((out / "labels").rglob("*.txt"))), 9)
        self.assertEqual(len(set(im["image_id"] for im in manifest["images"])), 9)
        split = {im["image_id"]: im["split"] for im in manifest["images"]}
        self.assertEqual(split[self.rows[0]], split[self.rows[2]])
        with self.assertRaises(ValueError):
            export_yolo(self.db, out)

    def test_prediction_is_atomic_and_does_not_overwrite(self):
        box = {"class_name": "car", "x_center": .5, "y_center": .5,
               "width": .3, "height": .3, "confidence": .87}
        self.assertEqual(self.db.add_yolo_predictions(self.rows[0], [box, box]), 2)
        self.assertEqual(self.db.add_yolo_predictions(self.rows[0], [box]), 0)
        self.assertEqual(len(self.db.get_annotations(self.rows[0])), 2)
        self.assertTrue(all(a["source"] == "yolo" for a in self.db.get_annotations(self.rows[0])))
        invalid = {**box, "width": 1.9}
        self.assertEqual(self.db.add_yolo_predictions(self.rows[1], [invalid]), 0)
        self.assertEqual(len(self.db.get_annotations(self.rows[1])), 0)

    def test_quality_report_does_not_treat_empty_as_bad_box(self):
        cls = self.db.add_class("car")
        self.db.add_annotation(self.rows[0], cls, 0.1, .5, .4, .3)
        report = build_quality_report(self.db.get_images(), self.db.get_all_annotations(), self.root)
        self.assertEqual(report["images"], 9)
        self.assertEqual(report["empty_images"], 8)
        self.assertEqual(report["invalid_boxes"], [1])
        self.assertGreaterEqual(len(report["duplicates"]["candidate_groups"]), 1)
        self.assertTrue(any("выходит за границы" in issue for issue in report["warnings"]))

    def test_split_invalid_ratio_rejected(self):
        with self.assertRaises(ValueError):
            plan_split(self.db.get_images(), [], .7, .3, .2)


if __name__ == "__main__":
    unittest.main()
