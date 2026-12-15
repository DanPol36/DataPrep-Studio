from __future__ import annotations

from PyQt6.QtCore import Qt, QRectF, QPointF, pyqtSignal
from PyQt6.QtGui import QImage, QPainter, QPen, QColor, QFont
from PyQt6.QtWidgets import QWidget


class ImageAnnotationCanvas(QWidget):
    """Image preview with drawing support for normalized bounding boxes."""

    boxDrawn = pyqtSignal(float, float, float, float)
    boxEdited = pyqtSignal(int, float, float, float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 420)
        self.setMouseTracking(True)
        self._image = QImage()
        self._display_rect = QRectF()
        self._annotations: list[dict] = []
        self._drawing = False
        self._editing = None
        self._start = QPointF()
        self._current = QPointF()
        self._status = "Откройте проект и импортируйте изображения"

    def set_status(self, status: str) -> None:
        self._status = status
        self.update()

    def set_image(self, path: str | None, annotations: list[dict] | None = None) -> None:
        self._image = QImage(path) if path else QImage()
        if self._image.isNull():
            self._image = QImage()
        self._annotations = annotations or []
        self._drawing = False
        self._editing = None
        self._status = "Зажмите левую кнопку мыши и протяните рамку вокруг объекта"
        self.update()

    def set_annotations(self, annotations: list[dict]) -> None:
        self._annotations = annotations
        self.update()

    def _image_rect(self) -> QRectF:
        if self._image.isNull():
            return QRectF()
        image_size = self._image.size()
        scale = min(self.width() / image_size.width(), self.height() / image_size.height())
        width = image_size.width() * scale
        height = image_size.height() * scale
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def _to_normalized(self, point: QPointF) -> QPointF | None:
        rect = self._display_rect
        if rect.isNull() or rect.width() <= 0 or rect.height() <= 0 or not rect.contains(point):
            return None
        x = (point.x() - rect.left()) / rect.width()
        y = (point.y() - rect.top()) / rect.height()
        return QPointF(min(1.0, max(0.0, x)), min(1.0, max(0.0, y)))

    def _box_rect(self, ann):
        r = self._display_rect
        return QRectF(r.left() + (ann["x_center"] - ann["width"] / 2) * r.width(),
                      r.top() + (ann["y_center"] - ann["height"] / 2) * r.height(),
                      ann["width"] * r.width(), ann["height"] * r.height())

    def _hit(self, point):
        for ann in reversed(self._annotations):
            rect = self._box_rect(ann)
            corners = [rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight()]
            for i, corner in enumerate(corners):
                if abs(point.x() - corner.x()) <= 9 and abs(point.y() - corner.y()) <= 9:
                    return ann, i
            if rect.contains(point):
                return ann, "move"
        return None

    def paintEvent(self, event):  # noqa: N802 - Qt event name
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f2f4f7"))
        if self._image.isNull():
            painter.setPen(QColor("#5e6875"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._status)
            return

        self._display_rect = self._image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(self._display_rect, self._image)

        for idx, ann in enumerate(self._annotations, start=1):
            rect = self._box_rect(ann)
            x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
            painter.setPen(QPen(QColor("#10a37f"), 2))
            painter.drawRect(QRectF(x, y, w, h))
            painter.fillRect(QRectF(x-4, y-4, 8, 8), QColor("#ff8c00"))
            painter.fillRect(QRectF(x+w-4, y-4, 8, 8), QColor("#ff8c00"))
            painter.fillRect(QRectF(x-4, y+h-4, 8, 8), QColor("#ff8c00"))
            painter.fillRect(QRectF(x+w-4, y+h-4, 8, 8), QColor("#ff8c00"))
            confidence = ann.get("confidence")
            label = f"{ann.get('class_name', 'object')} #{idx}" + (f" ({confidence:.0%})" if confidence is not None else "")
            painter.setFont(QFont("Arial", 9, QFont.Weight.DemiBold))
            painter.fillRect(QRectF(x, max(0, y - 21), min(220, max(80, len(label) * 7)), 20), QColor("#10a37f"))
            painter.setPen(QColor("white"))
            painter.drawText(QRectF(x + 4, max(0, y - 21), 220, 20), Qt.AlignmentFlag.AlignVCenter, label)

        if self._drawing:
            rect = QRectF(self._start, self._current).normalized()
            painter.setPen(QPen(QColor("#ff8c00"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(rect)

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._image.isNull():
            return
        self._display_rect = self._image_rect()
        norm = self._to_normalized(event.position())
        if norm is None:
            return
        hit = self._hit(event.position())
        if hit:
            ann, mode = hit
            self._editing = (ann["id"], mode, self._box_rect(ann), event.position())
            return
        self._start = event.position()
        self._current = event.position()
        self._drawing = True
        self.update()

    def mouseMoveEvent(self, event):  # noqa: N802
        if self._editing:
            ann_id, mode, original, start = self._editing
            bounds = self._display_rect
            p = event.position()
            p = QPointF(max(bounds.left(), min(bounds.right(), p.x())), max(bounds.top(), min(bounds.bottom(), p.y())))
            rect = QRectF(original)
            if mode == "move":
                dx, dy = p.x()-start.x(), p.y()-start.y()
                dx = max(bounds.left()-rect.left(), min(bounds.right()-rect.right(), dx))
                dy = max(bounds.top()-rect.top(), min(bounds.bottom()-rect.bottom(), dy))
                rect.translate(dx, dy)
            else:
                fixed = [rect.bottomRight(), rect.bottomLeft(), rect.topRight(), rect.topLeft()][mode]
                rect = QRectF(fixed, p).normalized()
            if rect.width() >= 4 and rect.height() >= 4:
                for ann in self._annotations:
                    if ann["id"] == ann_id:
                        ann.update(x_center=(rect.center().x()-bounds.left())/bounds.width(),
                                   y_center=(rect.center().y()-bounds.top())/bounds.height(),
                                   width=rect.width()/bounds.width(), height=rect.height()/bounds.height())
                        break
                self.update()
            return
        if self._drawing:
            self._current = event.position()
            self.update()

    def mouseReleaseEvent(self, event):  # noqa: N802
        if self._editing and event.button() == Qt.MouseButton.LeftButton:
            ann_id = self._editing[0]
            self._editing = None
            for ann in self._annotations:
                if ann["id"] == ann_id:
                    self.boxEdited.emit(ann_id, ann["x_center"], ann["y_center"], ann["width"], ann["height"])
                    break
            return
        if not self._drawing or event.button() != Qt.MouseButton.LeftButton:
            return
        self._current = event.position()
        self._drawing = False
        self._display_rect = self._image_rect()
        a = self._to_normalized(self._start)
        b = self._to_normalized(self._current)
        self.update()
        if a is None or b is None:
            return
        x1, x2 = sorted((a.x(), b.x()))
        y1, y2 = sorted((a.y(), b.y()))
        width, height = x2 - x1, y2 - y1
        if width < 0.004 or height < 0.004:
            return
        self.boxDrawn.emit((x1 + x2) / 2, (y1 + y2) / 2, width, height)
