"""Assert the model chooser is a MainWindow method (not an accidental top-level function)."""
import ast
from pathlib import Path
import unittest


class TestBundleUIStructure(unittest.TestCase):
    def test_new_methods_belong_to_main_window(self):
        source = Path(__file__).resolve().parents[1] / 'dataprep' / 'main_window.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'MainWindow')
        methods = {node.name for node in window.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({'_get_yolo_weights', '_refresh_model_status', 'choose_yolo_model',
                         'batch_annotate', 'auto_annotate'} <= methods)
