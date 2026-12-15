"""Portable tests for built-in weights resolver; no torch/Qt required."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dataprep.model_resources import MODEL_NAME, bundled_yolo_weights, model_candidates


class TestBundledModel(unittest.TestCase):
    def test_model_name(self):
        self.assertEqual(MODEL_NAME, 'yolo11n.pt')

    def test_source_default(self):
        with patch.object(sys, 'frozen', False, create=True):
            with patch.object(sys, '_MEIPASS', '', create=True):
                self.assertTrue(str(model_candidates()[0]).endswith('models/yolo11n.pt'))

    def test_frozen_path(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(sys, 'frozen', True, create=True):
                with patch.object(sys, '_MEIPASS', d, create=True):
                    self.assertEqual(model_candidates(), (Path(d) / 'models' / 'yolo11n.pt',))
                    self.assertIsNone(bundled_yolo_weights())
                    model_dir = Path(d) / 'models'
                    model_dir.mkdir()
                    weight = model_dir / 'yolo11n.pt'
                    weight.write_bytes(b'placeholder')
                    self.assertEqual(bundled_yolo_weights(), weight)


if __name__ == '__main__':
    unittest.main()
