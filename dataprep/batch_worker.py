"""Long-running YOLO inference and image audit run off the GUI thread."""
from __future__ import annotations

import threading
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from .dataset_tools import AuditCancelled, build_quality_report


class BatchYOLOWorker(QThread):
    progress = pyqtSignal(int, int, str)
    prediction = pyqtSignal(int, object)  # image_id, list[dict]; SQLite writes in GUI thread
    issue = pyqtSignal(str)
    completed = pyqtSignal(int, int, bool)  # processed, attempted, cancelled
    error = pyqtSignal(str)

    def __init__(self, images, project_dir: Path, weights: str, confidence: float, parent=None):
        super().__init__(parent)
        self.images = list(images)
        self.project_dir = Path(project_dir)
        self.weights = weights
        self.confidence = confidence
        self._stop = threading.Event()

    def cancel(self):
        self._stop.set()

    def run(self):
        try:
            from ultralytics import YOLO
            model = YOLO(self.weights)
            successful = 0
            for index, image in enumerate(self.images, 1):
                if self._stop.is_set():
                    break
                path = self.project_dir / image["rel_path"]
                if not path.is_file():
                    self.issue.emit(f"{image['filename']}: файл не найден")
                else:
                    try:
                        results = model.predict(source=str(path), conf=self.confidence, verbose=False)
                        detected = []
                        for result in results:
                            boxes = getattr(result, "boxes", None)
                            if boxes is None:
                                continue
                            for box in boxes:
                                cls = int(box.cls[0].item())
                                names = result.names
                                name = str(names.get(cls, f"class_{cls}") if isinstance(names, dict) else names[cls])
                                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                                iw, ih = image["width"], image["height"]
                                x1, x2 = sorted((min(iw, max(0.0, x1)), min(iw, max(0.0, x2))))
                                y1, y2 = sorted((min(ih, max(0.0, y1)), min(ih, max(0.0, y2))))
                                if iw <= 0 or ih <= 0 or x2 <= x1 or y2 <= y1:
                                    continue
                                detected.append({
                                    "class_name": name,
                                    "x_center": ((x1 + x2) / 2) / iw,
                                    "y_center": ((y1 + y2) / 2) / ih,
                                    "width": (x2 - x1) / iw,
                                    "height": (y2 - y1) / ih,
                                    "confidence": float(box.conf[0].item()),
                                })
                        self.prediction.emit(image["id"], detected)
                        successful += 1
                    except Exception as exc:
                        self.issue.emit(f"{image['filename']}: {exc}")
                self.progress.emit(index, len(self.images), image["filename"])
            self.completed.emit(successful, len(self.images), self._stop.is_set())
        except Exception as exc:
            self.error.emit(f"Не удалось загрузить/запустить YOLO: {exc}")


class AuditWorker(QThread):
    progress = pyqtSignal(int, int, str)
    result = pyqtSignal(object)
    error = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, images, annotations, project_dir: Path, parent=None):
        super().__init__(parent)
        self.images = list(images)
        self.annotations = list(annotations)
        self.project_dir = Path(project_dir)
        self._stop = threading.Event()

    def cancel(self):
        self._stop.set()

    def run(self):
        try:
            report = build_quality_report(
                self.images, self.annotations, self.project_dir,
                progress=lambda n, total: self.progress.emit(n, total, "Проверка изображений"),
                cancelled=self._stop.is_set,
            )
            if self._stop.is_set():
                self.cancelled.emit()
            else:
                self.result.emit(report)
        except AuditCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.error.emit(f"Не удалось проверить датасет: {exc}")
