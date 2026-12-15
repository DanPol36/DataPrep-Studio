"""Regression tests for non-destructive deduplication and validated YOLO export."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from dataprep.database import ProjectDatabase
from dataprep.duplicate_cleanup import apply_exact_cleanup, preview_exact_cleanup
from dataprep.exporters import export_yolo, validate_yolo_export


class DedupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "images").mkdir()
        self.db = ProjectDatabase(self.root)
        self.cat = self.db.add_class("cat")
        self.dog = self.db.add_class("dog")
        # Three images with exactly matching bytes, plus one unique image.
        original = Image.new("RGB", (80, 60), "white")
        pen = ImageDraw.Draw(original)
        pen.ellipse((5, 8, 35, 40), fill="blue")
        original.save(self.root / "images" / "a.png")
        self.ids = []
        data = (self.root / "images" / "a.png").read_bytes()
        for name in ("a.png", "b.png", "c.png"):
            (self.root / "images" / name).write_bytes(data)
            self.ids.append(self.db.add_image(name, f"images/{name}", 80, 60))
        other = Image.new("RGB", (80, 60), "black")
        other.save(self.root / "images" / "unique.png")
        self.unique_id = self.db.add_image("unique.png", "images/unique.png", 80, 60)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_preview_preserves_manually_labeled_survivor(self):
        self.db.add_annotation(self.ids[1], self.cat, .5, .5, .25, .25, source="manual")
        preview = preview_exact_cleanup(self.db)
        self.assertEqual(len(preview["groups"]), 1)
        plan = preview["groups"][0]
        self.assertEqual(plan["kept_id"], self.ids[1])
        self.assertEqual(plan["excluded_ids"], [self.ids[0], self.ids[2]])

    def test_cleanup_copies_missing_annotation_preserves_originals_and_restore(self):
        self.db.add_annotation(self.ids[0], self.cat, .3, .3, .2, .2, source="manual")
        self.db.add_annotation(self.ids[1], self.cat, .7, .7, .2, .2, source="yolo", confidence=.81)
        self.db.add_annotation(self.ids[2], self.cat, .3, .3, .2, .2, source="yolo", confidence=.90)
        preview = preview_exact_cleanup(self.db)
        keeper = preview["groups"][0]["kept_id"]
        self.assertEqual(keeper, self.ids[0])
        self.assertEqual(preview["groups"][0]["copy_count"], 1)
        result = apply_exact_cleanup(self.db, [self.ids])
        self.assertEqual(result["excluded_images"], 2)
        self.assertEqual(result["copied_annotations"], 1)
        self.assertEqual(result["overlapping_annotations"], 1)
        self.assertTrue(Path(result["backup_path"]).exists())
        self.assertEqual(len(self.db.get_images()), 2)
        self.assertEqual(len(self.db.get_images(include_excluded=True)), 4)
        self.assertEqual(len(self.db.get_all_annotations()), 2)
        self.assertEqual(len(self.db.get_all_annotations(include_excluded=True)), 4)
        self.assertEqual(len(self.db.get_annotations(self.ids[1])), 1)
        self.assertEqual(len(self.db.get_annotations(self.ids[2])), 1)
        self.assertEqual(len(self.db.get_annotations(keeper)), 2)
        self.assertEqual(len(list((self.root / "images").glob("*.png"))), 4)
        self.assertEqual(preview_exact_cleanup(self.db)["groups"], [])
        # Original bytes survive, and rows remain accessible after undo.
        self.assertEqual(self.db.restore_all_exclusions(), 2)
        self.assertEqual(len(self.db.get_images()), 4)
        self.assertEqual(len(self.db.get_all_annotations()), 4)
        self.assertEqual(self.db.get_exclusions(), [])

    def test_manual_edit_or_delete_merged_annotation_remains_available(self):
        self.db.add_annotation(self.ids[0], self.cat, .2, .2, .2, .2, source="manual")
        self.db.add_annotation(self.ids[1], self.dog, .8, .8, .2, .2, source="yolo")
        result = apply_exact_cleanup(self.db, [self.ids])
        self.assertEqual(result["copied_annotations"], 1)
        copied = self.db.connection.execute(
            "SELECT copied_annotation_id FROM duplicate_annotation_transfers LIMIT 1"
        ).fetchone()[0]
        self.db.update_annotation_box(copied, .7, .7, .2, .2)
        self.db.delete_annotation(copied)
        self.assertIsNone(self.db.connection.execute(
            "SELECT copied_annotation_id FROM duplicate_annotation_transfers LIMIT 1"
        ).fetchone()[0])

    def test_cleanup_empty_annotations_does_not_invent_boxes(self):
        result = apply_exact_cleanup(self.db, [self.ids])
        self.assertEqual(result["copied_annotations"], 0)
        self.assertEqual(result["remaining_active_images"], 2)

    def test_mutated_file_refused_without_any_changes(self):
        selected = preview_exact_cleanup(self.db)["groups"][0]["image_ids"]
        (self.root / "images" / "b.png").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            apply_exact_cleanup(self.db, [selected])
        self.assertEqual(len(self.db.get_images()), 4)
        self.assertEqual(self.db.get_exclusions(), [])

    def test_conflicting_class_does_not_hide_either_label(self):
        self.db.add_annotation(self.ids[0], self.cat, .5, .5, .3, .3)
        self.db.add_annotation(self.ids[1], self.dog, .5, .5, .3, .3)
        group = preview_exact_cleanup(self.db)["groups"][0]
        self.assertTrue(group["conflicts"])
        with self.assertRaisesRegex(ValueError, "противоречивые классы"):
            apply_exact_cleanup(self.db, [self.ids])
        self.assertEqual(len(self.db.get_images()), 4)

    def test_only_sha_identical_are_automatic(self):
        # Same pixels but PNG output with metadata is byte-different.
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo()
        info.add_text("comment", "test")
        with Image.open(self.root / "images" / "a.png") as image:
            image.save(self.root / "images" / "same_pixels.png", pnginfo=info)
        extra_id = self.db.add_image("same_pixels.png", "images/same_pixels.png", 80, 60)
        preview = preview_exact_cleanup(self.db)
        group = preview["groups"][0]["image_ids"]
        self.assertNotIn(extra_id, group)
        self.assertGreaterEqual(preview["near_match_pairs"], 1)

    def test_yolo_export_after_cleanup_and_validate(self):
        self.db.add_annotation(self.ids[0], self.cat, .5, .5, .25, .25)
        apply_exact_cleanup(self.db, [self.ids])
        destination = self.root / "final_export"
        self.assertEqual(export_yolo(self.db, destination), 2)
        manifest = json.loads((destination / "split_manifest.json").read_text())
        self.assertEqual(manifest["excluded_duplicate_images"], 2)
        self.assertEqual(sum(manifest["counts_actual"].values()), 2)
        validation = json.loads((destination / "export_validation.json").read_text())
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["images_checked"], 2)
        self.assertTrue(validate_yolo_export(destination)["valid"])
        self.assertFalse(any(p.name.startswith(".final_export_building_") for p in self.root.iterdir()))

    def test_export_rollback_on_copy_failure(self):
        with patch("dataprep.exporters.shutil.copy2", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                export_yolo(self.db, self.root / "failed_export")
        self.assertFalse((self.root / "failed_export").exists())
        self.assertFalse(any(p.name.startswith(".failed_export_building_") for p in self.root.iterdir()))

    def test_export_refuses_bad_coordinates(self):
        self.db.add_annotation(self.ids[0], self.cat, .01, .5, .5, .2)
        with self.assertRaisesRegex(ValueError, "Некорректная рамка"):
            export_yolo(self.db, self.root / "broken")
        self.assertFalse((self.root / "broken").exists())


if __name__ == "__main__":
    unittest.main()
