import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from dataprep.database import ProjectDatabase
from dataprep.exporters import export_coco, export_yolo


class DatabaseExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        (self.root / "processed").mkdir()
        self.db = ProjectDatabase(self.root)
        source = self.root / "images" / "sample.png"
        Image.new("RGB", (100, 80), "white").save(source)
        self.image_id = self.db.add_image("sample.png", "images/sample.png", 100, 80)
        self.class_id = self.db.add_class("cat")
        self.db.add_annotation(self.image_id, self.class_id, 0.5, 0.5, 0.4, 0.2)

    def tearDown(self):
        self.db.close()
        self.temp.cleanup()

    def test_annotation_roundtrip(self):
        annotations = self.db.get_annotations(self.image_id)
        self.assertEqual(len(annotations), 1)
        self.assertEqual(annotations[0]["class_name"], "cat")
        self.assertAlmostEqual(annotations[0]["x_center"], 0.5)

    def test_yolo_export_creates_labels_and_yaml(self):
        output = self.root / "export_yolo"
        count = export_yolo(self.db, output)
        self.assertEqual(count, 1)
        yaml_file = output / "dataset.yaml"
        self.assertTrue(yaml_file.exists())
        label_files = list((output / "labels" / "train").glob("*.txt"))
        self.assertEqual(len(label_files), 1)
        self.assertIn("1 0.500000 0.500000 0.400000 0.200000", label_files[0].read_text())

    def test_coco_export_copies_images_and_keeps_annotation(self):
        output = self.root / "annotations.json"
        count = export_coco(self.db, output)
        self.assertEqual(count, 1)
        payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(payload["images"][0]["width"], 100)
        self.assertEqual(payload["annotations"][0]["category_id"], 2)
        copied = output.parent / payload["images"][0]["file_name"]
        self.assertTrue(copied.exists())


if __name__ == "__main__":
    unittest.main()
