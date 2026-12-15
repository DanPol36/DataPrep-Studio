"""Interactive exact-duplicate preview. No mutation happens in this dialog."""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)


class CleanupPreviewDialog(QDialog):
    def __init__(self, preview: dict, project_dir: Path, db, parent=None):
        super().__init__(parent)
        self.preview = preview
        self.project_dir = Path(project_dir)
        self.db = db
        self.setWindowTitle("Предварительный просмотр очистки дубликатов")
        self.resize(1060, 690)
        root = QVBoxLayout(self)
        root.addWidget(QLabel(
            f"Активных изображений: {preview['active_images']}  |  "
            f"Групп ТОЧНЫХ совпадений SHA-256: {len(preview['groups'])}  |  "
            f"Похожих пар (НЕ очищаются): {preview['near_match_pairs']}\n"
            "Галочка = исключить лишние копии из активного набора. Файлы и исходная разметка остаются на месте."
        ))
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Группа / изображение", "Роль", "Аннотации / примечания"])
        self.tree.setColumnWidth(0, 530)
        self.tree.setColumnWidth(1, 150)
        self.tree.itemSelectionChanged.connect(self._show_selected)
        root.addWidget(self.tree, 4)
        for group in preview["groups"]:
            ids = group["image_ids"]
            title = f"Группа {ids[0]}  •  {len(ids)} идентичных файлов"
            item = QTreeWidgetItem([title, f"Сохранить #{group['kept_id']}",
                                    f"Объединить {group['copy_count']} рамок; перекрытия {group['skipped_overlaps']}"])
            item.setData(0, Qt.ItemDataRole.UserRole, ids)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            blocked = bool(group["conflicts"])
            item.setCheckState(0, Qt.CheckState.Unchecked if blocked else Qt.CheckState.Checked)
            if blocked:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                item.setText(2, "Конфликт классов: требуется ручная проверка")
                item.setToolTip(2, "\n".join(group["conflicts"][:10]))
            self.tree.addTopLevelItem(item)
            for image_id in ids:
                image = db.get_image(image_id)
                role = "ОСТАВИТЬ" if image_id == group["kept_id"] else "ИСКЛЮЧИТЬ"
                child = QTreeWidgetItem([f"#{image_id}  {image['filename']}", role,
                                         f"Рамок: {len(db.get_annotations(image_id))}"])
                child.setData(0, Qt.ItemDataRole.UserRole, ids)
                item.addChild(child)
            item.setExpanded(False)
        self.tree.expandToDepth(0)
        photos = QHBoxLayout()
        self.keeper_preview = self._new_photo_label()
        self.duplicate_preview = self._new_photo_label()
        photos.addWidget(self.keeper_preview, 1)
        photos.addWidget(self.duplicate_preview, 1)
        photo_host = QWidget()
        photo_host.setLayout(photos)
        root.addWidget(photo_host, 2)
        note = QLabel("Похожесть по dHash не доказывает идентичности. Здесь автоматически обрабатываются ТОЛЬКО байтовые SHA-256 совпадения.\n"
                      "Перед применением программа повторно проверит файлы, сохранит резервную копию project.db и попросит подтверждение.")
        note.setWordWrap(True)
        root.addWidget(note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Применить выбранные группы")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        root.addWidget(self.buttons)
        if self.tree.topLevelItemCount():
            self.tree.setCurrentItem(self.tree.topLevelItem(0))

    def _new_photo_label(self) -> QLabel:
        label = QLabel("Выберите группу")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumHeight(160)
        label.setStyleSheet("QLabel { background: #262626; color: #dddddd; border-radius: 8px; }")
        return label

    def _show_selected(self) -> None:
        current = self.tree.currentItem()
        if current is None:
            return
        parent = current.parent() or current
        image_ids = parent.data(0, Qt.ItemDataRole.UserRole)
        match = next((g for g in self.preview["groups"] if g["image_ids"] == image_ids), None)
        if not match:
            return
        keep_id = match["kept_id"]
        other_id = next(i for i in image_ids if i != keep_id)
        self._paint(self.keeper_preview, keep_id, "Сохранится в датасете")
        self._paint(self.duplicate_preview, other_id, "Исключается из активного датасета")

    def _paint(self, label: QLabel, image_id: int, role: str) -> None:
        image = self.db.get_image(image_id)
        path = self.project_dir / image["rel_path"]
        pix = QPixmap(str(path))
        if pix.isNull():
            label.setText(f"#{image_id} — не удалось показать превью")
            return
        pix = pix.scaled(450, 190, Qt.AspectRatioMode.KeepAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
        label.setPixmap(pix)
        label.setToolTip(f"{role}\n#{image_id}\n{image['filename']}")

    def selected_groups(self) -> list[list[int]]:
        groups = []
        for index in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(index)
            if item.checkState(0) == Qt.CheckState.Checked:
                groups.append(list(item.data(0, Qt.ItemDataRole.UserRole)))
        return groups
