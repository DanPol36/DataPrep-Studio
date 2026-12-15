from __future__ import annotations

import json
import shutil
import traceback
import uuid
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMainWindow,
    QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QToolBar, QVBoxLayout, QWidget, QListWidget, QListWidgetItem,
    QProgressBar, QApplication, QDialog,
)

from .canvas import ImageAnnotationCanvas
from .database import ProjectDatabase
from .exporters import export_coco, export_yolo
from .batch_worker import BatchYOLOWorker, AuditWorker
from .duplicate_cleanup import preview_exact_cleanup, apply_exact_cleanup
from .cleanup_dialog import CleanupPreviewDialog
from .model_resources import bundled_yolo_weights

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DataPrep Studio v0.4.0")
        self.resize(1280, 820)
        self.db: ProjectDatabase | None = None
        self.project_dir: Path | None = None
        self.current_image_id: int | None = None
        self._task_worker = None
        self._task_mode: str | None = None
        self._task_report = None
        self._task_issues: list[str] = []
        self._task_error = None
        self._batch_completion = None
        self._batch_objects = 0
        self._yolo_weights_override: Path | None = None
        self._build_ui()
        self._set_project_enabled(False)
        self.statusBar().showMessage("Создайте новый проект или откройте существующий")

    def _run_guarded(self, label: str, callback, *args):
        """Prevent uncaught exceptions in Qt callbacks from aborting the whole app.

        PyQt can terminate the process when an exception escapes a slot. This
        wrapper displays a short message and writes the full traceback to a log.
        """
        try:
            return callback(*args)
        except Exception as exc:
            details = traceback.format_exc()
            log_path = None
            try:
                if self.project_dir:
                    log_dir = self.project_dir / "logs"
                    log_dir.mkdir(parents=True, exist_ok=True)
                    log_path = log_dir / "app_errors.log"
                else:
                    log_path = Path.home() / "DataPrep_Studio_app_errors.log"
                with log_path.open("a", encoding="utf-8") as log_file:
                    log_file.write("\n" + "=" * 80 + "\n")
                    log_file.write(f"Действие: {label}\n")
                    log_file.write(details)
            except Exception:
                log_path = None

            message = (
                f"Не удалось выполнить действие «{label}».\n\n"
                f"{type(exc).__name__}: {exc}\n\n"
                "Приложение продолжит работу."
            )
            if log_path:
                message += f"\n\nПодробности ошибки сохранены в:\n{log_path}"
            self.statusBar().showMessage(f"Ошибка: {label}")
            QMessageBox.critical(self, f"Ошибка: {label}", message)
            return None

    def _build_ui(self) -> None:
        toolbar = QToolBar("Основные действия")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        actions = [
            ("Новый проект", self.new_project),
            ("Открыть проект", self.open_project),
            ("Импорт изображений", self.import_images),
            ("Экспорт YOLO", self.export_yolo),
            ("Экспорт COCO", self.export_coco),
            ("AI-разметка", self.auto_annotate),
            ("Пакетная YOLO", self.batch_annotate),
            ("Модель YOLO…", self.choose_yolo_model),
            ("Дубликаты", self.find_duplicates),
            ("Очистка дублей", self.cleanup_duplicates),
            ("Восстановить копии", self.restore_duplicates),
            ("Отчёт о качестве", self.quality_report),
        ]
        self._toolbar_actions = []
        for label, callback in actions:
            action = QAction(label, self)
            action.triggered.connect(
                lambda _checked=False, cb=callback, name=label: self._run_guarded(name, cb)
            )
            toolbar.addAction(action)
            self._toolbar_actions.append(action)

        root = QWidget()
        layout = QVBoxLayout(root)
        project_row = QHBoxLayout()
        self.project_label = QLabel("Проект не открыт")
        self.project_label.setStyleSheet("font-weight: 600; padding: 4px;")
        self.count_label = QLabel("Изображений: 0 | Аннотаций: 0")
        project_row.addWidget(self.project_label)
        project_row.addStretch(1)
        project_row.addWidget(self.count_label)
        layout.addLayout(project_row)

        self.model_status_label = QLabel()
        self._refresh_model_status()
        layout.addWidget(self.model_status_label)

        job_row = QHBoxLayout()
        self.job_label = QLabel("")
        self.job_progress = QProgressBar()
        self.job_progress.setRange(0, 100)
        self.job_progress.setValue(0)
        self.job_progress.setTextVisible(True)
        self.job_cancel = QPushButton("Остановить обработку")
        self.job_cancel.clicked.connect(self.cancel_task)
        job_row.addWidget(self.job_label)
        job_row.addWidget(self.job_progress, 1)
        job_row.addWidget(self.job_cancel)
        layout.addLayout(job_row)
        self.job_label.hide()
        self.job_progress.hide()
        self.job_cancel.hide()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Изображения проекта"))
        self.image_list = QListWidget()
        self.image_list.currentItemChanged.connect(
            lambda current, previous: self._run_guarded(
                "Выбор изображения", self.on_image_selected, current, previous
            )
        )
        left_layout.addWidget(self.image_list, 1)
        left_buttons = QHBoxLayout()
        self.import_button = QPushButton("Импорт…")
        self.import_button.clicked.connect(
            lambda _checked=False: self._run_guarded("Импорт изображений", self.import_images)
        )
        self.resize_button = QPushButton("Изменить размер")
        self.resize_button.clicked.connect(
            lambda _checked=False: self._run_guarded("Изменение размера", self.resize_images)
        )
        self.flip_button = QPushButton("Аугментация ↔")
        self.flip_button.clicked.connect(
            lambda _checked=False: self._run_guarded("Аугментация", self.horizontal_flip)
        )
        left_buttons.addWidget(self.import_button)
        left_buttons.addWidget(self.resize_button)
        left_buttons.addWidget(self.flip_button)
        left_layout.addLayout(left_buttons)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.canvas = ImageAnnotationCanvas()
        self.canvas.boxEdited.connect(
            lambda ann_id, x, y, w, h: self._run_guarded(
                "Изменение рамки", self.edit_box_from_canvas, ann_id, x, y, w, h
            )
        )
        self.canvas.boxDrawn.connect(
            lambda x, y, width, height: self._run_guarded(
                "Добавление аннотации", self.add_box_from_canvas, x, y, width, height
            )
        )
        right_layout.addWidget(self.canvas, 1)

        class_row = QHBoxLayout()
        class_row.addWidget(QLabel("Класс для новой рамки:"))
        self.class_combo = QComboBox()
        class_row.addWidget(self.class_combo, 1)
        self.add_class_button = QPushButton("+ Класс")
        self.add_class_button.clicked.connect(
            lambda _checked=False: self._run_guarded("Добавление класса", self.add_class)
        )
        class_row.addWidget(self.add_class_button)
        self.delete_annotation_button = QPushButton("Удалить выбранную рамку")
        self.delete_annotation_button.clicked.connect(
            lambda _checked=False: self._run_guarded(
                "Удаление аннотации", self.delete_selected_annotation
            )
        )
        class_row.addWidget(self.delete_annotation_button)
        right_layout.addLayout(class_row)

        right_layout.addWidget(QLabel("Аннотации текущего изображения"))
        self.annotation_table = QTableWidget(0, 6)
        self.annotation_table.setHorizontalHeaderLabels(["ID", "Класс", "X центр", "Y центр", "Источник", "Уверенность"])
        self.annotation_table.setColumnHidden(0, True)
        self.annotation_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.annotation_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.annotation_table.horizontalHeader().setStretchLastSection(True)
        self.annotation_table.setMaximumHeight(155)
        right_layout.addWidget(self.annotation_table)
        splitter.addWidget(right)
        splitter.setSizes([280, 950])
        layout.addWidget(splitter, 1)
        self.setCentralWidget(root)

        status_action = QAction("Журнал операций", self)
        status_action.triggered.connect(
            lambda _checked=False: self._run_guarded("Журнал операций", self.show_log)
        )
        self.menuBar().addAction(status_action)

    def _set_project_enabled(self, enabled: bool) -> None:
        for widget in (self.import_button, self.resize_button, self.flip_button, self.class_combo,
                       self.add_class_button, self.delete_annotation_button, self.annotation_table,
                       self.image_list, self.canvas):
            widget.setEnabled(enabled)

    def _close_project(self) -> None:
        if self.db:
            self.db.close()
        self.db = None
        self.project_dir = None
        self.current_image_id = None

    def new_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку для нового проекта")
        if not folder:
            return
        project_dir = Path(folder)
        if (project_dir / "project.db").exists():
            QMessageBox.warning(self, "Проект уже существует", "В этой папке уже есть DataPrep Studio. Используйте «Открыть проект».")
            return
        if any(project_dir.iterdir()):
            answer = QMessageBox.question(
                self, "Папка не пустая",
                "В выбранной папке уже есть файлы. Создать в ней проект DataPrep Studio?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            (project_dir / "images").mkdir(exist_ok=True)
            (project_dir / "processed").mkdir(exist_ok=True)
            metadata = {"name": project_dir.name, "application": "DataPrep Studio", "version": "0.4.0"}
            (project_dir / "project.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            self._load_project(project_dir)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка создания проекта", str(exc))

    def open_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку проекта DataPrep Studio")
        if not folder:
            return
        project_dir = Path(folder)
        if not (project_dir / "project.db").exists():
            QMessageBox.warning(self, "Не найден проект", "В выбранной папке нет файла project.db. Создайте новый проект или выберите правильную папку.")
            return
        try:
            self._load_project(project_dir)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка открытия проекта", str(exc))

    def _load_project(self, project_dir: Path) -> None:
        self._close_project()
        self.project_dir = project_dir
        self.db = ProjectDatabase(project_dir)
        self._set_project_enabled(True)
        self.project_label.setText(f"Проект: {project_dir.name}")
        self.refresh_classes()
        self.refresh_images()
        self.statusBar().showMessage(f"Открыт проект: {project_dir}")

    def refresh_classes(self, preserve_id: int | None = None) -> None:
        if not self.db:
            return
        if preserve_id is None:
            preserve_id = self.class_combo.currentData()
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for cls in self.db.get_classes():
            self.class_combo.addItem(cls["name"], cls["id"])
        index = self.class_combo.findData(preserve_id)
        if index >= 0:
            self.class_combo.setCurrentIndex(index)
        self.class_combo.blockSignals(False)

    def refresh_images(self, select_id: int | None = None) -> None:
        if not self.db:
            return
        self.image_list.blockSignals(True)
        self.image_list.clear()
        images = self.db.get_images()
        for image in images:
            item = QListWidgetItem(f"{image['filename']}  ({image['width']}×{image['height']})")
            item.setData(Qt.ItemDataRole.UserRole, image["id"])
            item.setToolTip(image["rel_path"])
            self.image_list.addItem(item)
            if image["id"] == select_id:
                self.image_list.setCurrentItem(item)
        self.image_list.blockSignals(False)
        if self.image_list.count() and self.image_list.currentItem() is None:
            self.image_list.setCurrentRow(0)
        if not images:
            self.current_image_id = None
            self.canvas.set_image(None)
            self.annotation_table.setRowCount(0)
        elif self.image_list.currentItem() is not None:
            # Selection changes were blocked during rebuild; refresh the canvas explicitly.
            self.on_image_selected(self.image_list.currentItem())
        self.update_counts()

    def on_image_selected(self, current: QListWidgetItem | None, previous=None) -> None:
        if not self.db or current is None:
            return
        image_id = current.data(Qt.ItemDataRole.UserRole)
        image = self.db.get_image(int(image_id))
        if not image:
            return
        self.current_image_id = int(image_id)
        path = self.project_dir / image["rel_path"]
        self.canvas.set_image(str(path), self.db.get_annotations(self.current_image_id))
        self.refresh_annotation_table()

    def import_images(self) -> None:
        if not self.db or not self.project_dir:
            QMessageBox.information(self, "Нет проекта", "Сначала создайте или откройте проект.")
            return
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "Выберите изображения", "",
            "Изображения (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff);;Все файлы (*)",
        )
        if not file_paths:
            return
        imported = 0
        errors = []
        for raw_path in file_paths:
            source = Path(raw_path)
            if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            destination_name = f"{uuid.uuid4().hex[:8]}_{source.name}"
            destination = self.project_dir / "images" / destination_name
            try:
                with Image.open(source) as img:
                    img.verify()
                with Image.open(source) as img:
                    width, height = img.size
                shutil.copy2(source, destination)
                image_id = self.db.add_image(destination_name, f"images/{destination_name}", width, height)
                imported += 1
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                errors.append(f"{source.name}: {exc}")
        self.refresh_images(image_id if imported else self.current_image_id)
        self.statusBar().showMessage(f"Импортировано изображений: {imported}")
        message = f"Успешно импортировано: {imported}"
        if errors:
            message += "\n\nНе удалось импортировать:\n" + "\n".join(errors[:8])
        QMessageBox.information(self, "Импорт завершён", message)

    def add_class(self) -> None:
        if not self.db:
            return
        name, accepted = QInputDialog.getText(self, "Новый класс", "Название класса:")
        if not accepted or not name.strip():
            return
        try:
            class_id = self.db.add_class(name)
            self.refresh_classes(class_id)
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось добавить класс", str(exc))

    def add_box_from_canvas(self, x_center: float, y_center: float, width: float, height: float) -> None:
        if not self.db or self.current_image_id is None:
            return
        class_id = self.class_combo.currentData()
        if class_id is None:
            QMessageBox.warning(self, "Нет класса", "Создайте или выберите класс перед разметкой.")
            return
        try:
            self.db.add_annotation(self.current_image_id, int(class_id), x_center, y_center, width, height)
            self.refresh_annotation_table()
            self.update_counts()
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка аннотации", str(exc))

    def edit_box_from_canvas(self, ann_id, x, y, w, h):
        if not self.db:
            return
        try:
            self.db.update_annotation_box(ann_id, x, y, w, h)
        finally:
            self.refresh_annotation_table()

    def _start_task(self, worker, mode: str) -> None:
        if self._task_worker is not None:
            QMessageBox.information(self, "Обработка уже выполняется", "Дождитесь завершения текущей операции.")
            return
        self._task_worker = worker
        self._task_mode = mode
        self._task_report = None
        self._task_issues = []
        self._task_error = None
        self._batch_completion = None
        self._batch_objects = 0
        for action in self._toolbar_actions:
            action.setEnabled(False)
        self._set_project_enabled(False)
        self.job_label.setText({"batch": "YOLO:", "quality": "Проверка:", "duplicates": "Дубликаты:", "cleanup": "Проверка копий:"}[mode])
        self.job_label.show()
        self.job_progress.setValue(0)
        self.job_progress.show()
        self.job_cancel.setEnabled(True)
        self.job_cancel.show()
        worker.progress.connect(self._task_progress)
        worker.error.connect(self._task_failed)
        worker.finished.connect(self._task_finished)
        if isinstance(worker, BatchYOLOWorker):
            worker.prediction.connect(self._batch_prediction)
            worker.issue.connect(self._task_issue)
            worker.completed.connect(self._batch_completed)
        else:
            worker.result.connect(self._audit_result)
            worker.cancelled.connect(lambda: self.statusBar().showMessage("Проверка отменена"))
        worker.start()

    def _task_progress(self, done: int, total: int, label: str) -> None:
        self.job_progress.setValue(round(done * 100 / max(total, 1)))
        self.job_progress.setFormat(f"{done}/{total} — %p%")
        self.statusBar().showMessage(f"{self._task_mode}: {done}/{total} — {label}")

    def _task_issue(self, message: str) -> None:
        self._task_issues.append(message)

    def _task_failed(self, message: str) -> None:
        self._task_error = message

    def _batch_prediction(self, image_id: int, detections: list[dict]) -> None:
        # This slot runs in Qt's GUI thread. Never share SQLite connections with a worker.
        if not self.db:
            return
        try:
            self._batch_objects += self.db.add_yolo_predictions(image_id, detections, only_if_empty=True)
        except Exception as exc:
            self._task_issue(f"Изображение #{image_id}: ошибка сохранения — {exc}")

    def _batch_completed(self, processed: int, attempted: int, cancelled: bool) -> None:
        self._batch_completion = (processed, attempted, cancelled)

    def _audit_result(self, report: dict) -> None:
        self._task_report = report

    def cancel_task(self) -> None:
        if self._task_worker is not None:
            self._task_worker.cancel()
            self.job_cancel.setEnabled(False)
            self.statusBar().showMessage("Запрошена остановка. Текущий файл обрабатывается до завершения…")

    def _task_finished(self) -> None:
        mode = self._task_mode
        worker = self._task_worker
        self._task_worker = None
        self._task_mode = None
        for action in self._toolbar_actions:
            action.setEnabled(True)
        self._set_project_enabled(self.db is not None)
        self.job_label.hide()
        self.job_progress.hide()
        self.job_cancel.hide()
        if worker is not None:
            worker.deleteLater()
        if self.db:
            self.refresh_classes()
            self.refresh_annotation_table()
        if self._task_error:
            QMessageBox.critical(self, "Ошибка обработки", self._task_error)
            return
        if mode == "batch":
            processed, attempted, cancelled = self._batch_completion or (0, 0, True)
            if self.db:
                self.db.log("Пакетная YOLO-разметка",
                            f"успешно={processed}/{attempted}; объектов={self._batch_objects}; "
                            f"прервана={cancelled}; ошибок={len(self._task_issues)}")
            text = (f"Успешно обработано изображений: {processed}/{attempted}\n"
                    f"Добавлено аннотаций: {self._batch_objects}\n"
                    f"Ошибок: {len(self._task_issues)}")
            if cancelled:
                text += "\nОстановлено пользователем; уже сохранённые рамки не потеряны."
            if self._task_issues:
                text += "\n\n" + "\n".join(self._task_issues[:8])
            self.statusBar().showMessage("Пакетная YOLO-разметка завершена" if not cancelled else "YOLO-разметка остановлена")
            QMessageBox.information(self, "Результат пакетной разметки", text)
        elif self._task_report is not None:
            self._save_audit_result(mode, self._task_report)


    def _refresh_model_status(self) -> None:
        """Display currently selected weights; never load the model at startup."""
        if self._yolo_weights_override is not None:
            self.model_status_label.setText(f"Модель YOLO: {self._yolo_weights_override.name} (пользовательская)")
        elif bundled_yolo_weights() is not None:
            self.model_status_label.setText("Модель YOLO: встроенная YOLO11n (работает без интернета)")
        else:
            self.model_status_label.setText("Модель YOLO: встроенные веса ещё не добавлены")

    def choose_yolo_model(self) -> None:
        """Optional custom weights; built-in model remains the default."""
        choices = ["Встроенная YOLO11n", "Выбрать собственную модель .pt…"]
        selected, ok = QInputDialog.getItem(
            self, "Модель YOLO", "Какие веса использовать для разметки?", choices, 0, False
        )
        if not ok:
            return
        if selected == choices[0]:
            self._yolo_weights_override = None
            if bundled_yolo_weights() is None:
                QMessageBox.warning(
                    self, "Модель не найдена",
                    "Встроенный файл models/yolo11n.pt пока отсутствует. "
                    "Для создания самостоятельного приложения запустите build_macos.command "
                    "или выберите собственный файл весов."
                )
        else:
            weights, _ = QFileDialog.getOpenFileName(
                self, "Выберите файл весов YOLO", "", "Веса YOLO (*.pt)"
            )
            if weights:
                self._yolo_weights_override = Path(weights).resolve()
        self._refresh_model_status()

    def _get_yolo_weights(self) -> str | None:
        """Return bundled weights or a custom fallback, without a mandatory file picker."""
        if self._yolo_weights_override is not None:
            if self._yolo_weights_override.is_file():
                return str(self._yolo_weights_override)
            QMessageBox.warning(
                self, "Модель не найдена",
                f"Выбранный файл больше не существует:\n{self._yolo_weights_override}\n"
                "Будет использована встроенная модель, если она доступна."
            )
            self._yolo_weights_override = None
            self._refresh_model_status()
        bundled = bundled_yolo_weights()
        if bundled is not None:
            return str(bundled)
        weights, _ = QFileDialog.getOpenFileName(
            self, "Встроенная модель отсутствует — выберите веса YOLO", "", "Веса YOLO (*.pt)"
        )
        return weights or None

    def batch_annotate(self) -> None:
        if not self.db or not self.project_dir:
            QMessageBox.information(self, "Нет проекта", "Сначала откройте проект.")
            return
        all_images = self.db.get_images()
        annotated = {ann["image_id"] for ann in self.db.get_all_annotations()}
        images = [im for im in all_images if im["id"] not in annotated]
        if not images:
            QMessageBox.information(self, "Нечего размечать", "На всех изображениях уже есть аннотации.")
            return
        answer = QMessageBox.question(
            self, "Пакетная YOLO-разметка",
            f"Будут обработаны только {len(images)} изображений без разметки из {len(all_images)}.\n"
            f"Существующие (включая исправленные вручную) аннотации останутся без изменений.\n\n"
            "Продолжить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        weights = self._get_yolo_weights()
        if not weights:
            return
        confidence, accepted = QInputDialog.getDouble(
            self, "Параметры YOLO", "Порог уверенности (confidence):", 0.25, 0.01, 0.99, 2
        )
        if not accepted:
            return
        self._start_task(BatchYOLOWorker(images, self.project_dir, weights, confidence, self), "batch")

    def quality_report(self) -> None:
        self._start_audit("quality")

    def find_duplicates(self) -> None:
        self._start_audit("duplicates")

    def cleanup_duplicates(self) -> None:
        """Read-only audit in worker, then preview and explicit confirmation."""
        self._start_audit("cleanup")

    def restore_duplicates(self) -> None:
        if not self.db:
            QMessageBox.information(self, "Нет проекта", "Сначала откройте проект.")
            return
        excluded = self.db.get_exclusions()
        if not excluded:
            QMessageBox.information(self, "Нет исключённых копий", "Нет изображений, ожидающих восстановления.")
            return
        answer = QMessageBox.question(
            self, "Восстановить исключённые изображения?",
            f"Вернуть {len(excluded)} изображений в активный датасет?\n\n"
            "Ни один файл и ни одна рамка не будут удалены. "
            "Скопированные при объединении аннотации также сохранятся.\n\n"
            "Создать резервную копию базы и восстановить все исключённые?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        backup = self.db.backup_database("before_restore")
        restored = self.db.restore_all_exclusions()
        self.refresh_images()
        QMessageBox.information(
            self, "Копии восстановлены",
            f"Восстановлено изображений: {restored}\n"
            f"Резервная копия БД: {backup}\n\n"
            "Оригинальная разметка сохранена. Перенесённые рамки также остались у сохранённых изображений.",
        )

    def _preview_cleanup(self, report: dict) -> None:
        if not self.db or not self.project_dir:
            return
        preview = preview_exact_cleanup(self.db, report["duplicates"])
        groups = preview["groups"]
        if not groups:
            QMessageBox.information(
                self, "Очистка дубликатов",
                "Новых абсолютно одинаковых файлов (SHA-256) не найдено.\n"
                f"Уже исключено: {preview['already_excluded']}.\n"
                "Визуально похожие, но не идентичные файлы программа не исключает автоматически.",
            )
            return
        dialog = CleanupPreviewDialog(preview, self.project_dir, self.db, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = dialog.selected_groups()
        if not chosen:
            QMessageBox.information(self, "Ничего не выбрано", "Не выбрана ни одна группа для очистки.")
            return
        selected_images = sum(len(g) - 1 for g in chosen)
        answer = QMessageBox.question(
            self, "Подтвердите очистку",
            f"Выбрано групп: {len(chosen)}\n"
            f"Будет исключено из активной выборки: {selected_images} изображений.\n\n"
            "Исходные файлы, аннотации и записи в SQLite не удаляются. "
            "Уникальная разметка копируется к оставляемому изображению.\n"
            "Перед изменением будет создана резервная копия project.db.\n\nПрименить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        outcome = apply_exact_cleanup(self.db, chosen)
        self.refresh_images()
        QMessageBox.information(
            self, "Очистка дубликатов завершена",
            f"Групп обработано: {outcome['groups']}\n"
            f"Исключено копий: {outcome['excluded_images']}\n"
            f"Скопировано уникальных рамок: {outcome['copied_annotations']}\n"
            f"Пропущено совпадающих рамок: {outcome['overlapping_annotations']}\n"
            f"Активных изображений: {outcome['remaining_active_images']}\n\n"
            f"Резервная копия: {outcome['backup_path']}\n\n"
            "В любой момент можно нажать «Восстановить копии». "
            "Файлы на диске не удалялись.",
        )

    def _start_audit(self, mode: str) -> None:
        if not self.db or not self.project_dir:
            QMessageBox.information(self, "Нет проекта", "Сначала откройте проект.")
            return
        images = self.db.get_images()
        if not images:
            QMessageBox.information(self, "Нет изображений", "Сначала импортируйте изображения.")
            return
        worker = AuditWorker(images, self.db.get_all_annotations(), self.project_dir, self)
        self._start_task(worker, mode)

    def _save_audit_result(self, mode: str, report: dict) -> None:
        if not self.project_dir or not self.db:
            return
        if mode == "cleanup":
            self._run_guarded("Очистка дубликатов", self._preview_cleanup, report)
            return
        duplicates = report["duplicates"]
        if mode == "duplicates":
            payload = {"images": report["images"], "duplicates": duplicates,
                       "note": "Это кандидаты. Проверьте визуально; файлы не удалены."}
            groups = duplicates["candidate_groups"]
            summary = (f"Групп возможных дубликатов: {len(groups)}\n"
                       f"Групп полностью одинаковых файлов: {len(duplicates['exact_groups'])}\n"
                       f"Пар визуально похожих: {len(duplicates['similar_pairs'])}\n"
                       "Файлы не изменены и не удалены.")
            if groups:
                summary += "\n\nПримеры групп:\n" + "\n".join(
                    " • " + ", ".join(group["filenames"][:3]) for group in groups[:5])
            filename = "duplicates_report.json"
            title = "Поиск дубликатов"
        else:
            payload = report
            summary = (f"Изображений: {report['images']}\n"
                       f"Аннотаций: {report['annotations']}\n"
                       f"Без разметки: {report['empty_images']} (не обязательно ошибка)\n"
                       f"Подозрительных рамок: {len(report['invalid_boxes'])}\n"
                       f"Групп возможных дубликатов: {len(duplicates['candidate_groups'])}\n"
                       f"Предупреждений: {len(report['warnings'])}")
            filename = "quality_report.json"
            title = "Отчёт о качестве"
        output, _ = QFileDialog.getSaveFileName(
            self, "Сохранить результат", str(self.project_dir / filename), "JSON (*.json)")
        if output:
            Path(output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self.db.log(title, output)
            summary += f"\n\nФайл отчёта: {output}"
        else:
            summary += "\n\nСохранение отчёта отменено."
        QMessageBox.information(self, title, summary)

    def refresh_annotation_table(self) -> None:
        self.annotation_table.setRowCount(0)
        if not self.db or self.current_image_id is None:
            self.canvas.set_annotations([])
            return
        annotations = self.db.get_annotations(self.current_image_id)
        self.canvas.set_annotations(annotations)
        for ann in annotations:
            row = self.annotation_table.rowCount()
            self.annotation_table.insertRow(row)
            values = [str(ann["id"]), ann["class_name"], f"{ann['x_center']:.3f}", f"{ann['y_center']:.3f}", ann["source"], f"{ann['confidence']:.1%}" if ann["confidence"] is not None else "—"]
            for column, value in enumerate(values):
                self.annotation_table.setItem(row, column, QTableWidgetItem(value))
        self.update_counts()

    def delete_selected_annotation(self) -> None:
        if not self.db:
            return
        row = self.annotation_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Аннотация не выбрана", "Выберите строку с аннотацией для удаления.")
            return
        item = self.annotation_table.item(row, 0)
        if item:
            self.db.delete_annotation(int(item.text()))
            self.refresh_annotation_table()

    def resize_images(self) -> None:
        if not self.db or not self.project_dir:
            return
        max_width, accepted = QInputDialog.getInt(self, "Предобработка", "Максимальная ширина (px):", 1280, 64, 12000, 64)
        if not accepted:
            return
        max_height, accepted = QInputDialog.getInt(self, "Предобработка", "Максимальная высота (px):", 1280, 64, 12000, 64)
        if not accepted:
            return
        count = 0
        errors = []
        for image in self.db.get_images():
            source = self.project_dir / image["rel_path"]
            try:
                with Image.open(source) as original:
                    processed = original.copy()
                    processed.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
                    ext = source.suffix.lower() or ".png"
                    name = f"{uuid.uuid4().hex[:8]}_resized_{source.stem}{ext}"
                    target = self.project_dir / "processed" / name
                    if processed.mode not in ("RGB", "RGBA"):
                        processed = processed.convert("RGB")
                    processed.save(target)
                    width, height = processed.size
                self.db.update_image_path(image["id"], name, f"processed/{name}", width, height)
                count += 1
            except Exception as exc:
                errors.append(f"{image['filename']}: {exc}")
        self.refresh_images(self.current_image_id)
        msg = f"Обработано изображений: {count}. Исходные файлы в папке images не изменялись."
        if errors:
            msg += "\n\nОшибки:\n" + "\n".join(errors[:8])
        QMessageBox.information(self, "Предобработка завершена", msg)

    def horizontal_flip(self) -> None:
        if not self.db or not self.project_dir:
            return
        # Avoid repeatedly augmenting already generated horizontal-flip copies.
        images = [row for row in self.db.get_images() if "_hflip_" not in row["filename"]]
        if not images:
            QMessageBox.information(self, "Нет изображений", "Нет исходных изображений для аугментации.")
            return
        count = 0
        errors = []
        for image in images:
            source = self.project_dir / image["rel_path"]
            try:
                with Image.open(source) as original:
                    flipped = ImageOps.mirror(original)
                    if flipped.mode not in ("RGB", "RGBA"):
                        flipped = flipped.convert("RGB")
                    ext = source.suffix.lower() or ".png"
                    name = f"{uuid.uuid4().hex[:8]}_hflip_{source.stem}{ext}"
                    target = self.project_dir / "images" / name
                    flipped.save(target)
                    width, height = flipped.size
                target_id = self.db.add_image(name, f"images/{name}", width, height)
                self.db.clone_annotations_for_flip(image["id"], target_id)
                count += 1
            except Exception as exc:
                errors.append(f"{image['filename']}: {exc}")
        self.refresh_images()
        msg = f"Создано отражённых копий: {count}. Координаты рамок отражены горизонтально."
        if errors:
            msg += "\n\nОшибки:\n" + "\n".join(errors[:8])
        QMessageBox.information(self, "Аугментация завершена", msg)

    def export_yolo(self) -> None:
        if not self.db:
            QMessageBox.information(self, "Нет проекта", "Сначала откройте проект.")
            return
        ratio_text, accepted = QInputDialog.getText(
            self, "Разделение датасета", "Доли train / val / test в процентах (сумма = 100):",
            text="70 / 20 / 10")
        if not accepted:
            return
        try:
            ratios = [int(x.strip()) for x in ratio_text.split("/")]
            if len(ratios) != 3 or any(x < 0 or x > 100 for x in ratios) or sum(ratios) != 100:
                raise ValueError("Введите три целых числа через /, например 70 / 20 / 10 (сумма 100)")
        except ValueError as exc:
            QMessageBox.warning(self, "Неверные доли", str(exc))
            return
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку для экспорта YOLO")
        if not folder:
            return
        try:
            base = Path(folder) / "dataprep_yolo"
            target = base
            index = 2
            while target.exists():
                target = Path(f"{base}_{index}")
                index += 1
            count = export_yolo(self.db, target,
                                train_ratio=ratios[0] / 100, val_ratio=ratios[1] / 100,
                                test_ratio=ratios[2] / 100, seed=42)
            manifest = json.loads((target / "split_manifest.json").read_text(encoding="utf-8"))
            counts = manifest["counts_actual"]
            self.db.log("Экспорт YOLO", f"images={count}; split={counts}; output={target}")
            QMessageBox.information(
                self, "Экспорт завершён",
                f"Изображений: {count}\nTrain: {counts['train']}\n"
                f"Validation: {counts['val']}\nTest: {counts['test']}\n\n"
                f"Результат: {target}\nКонфигурация: dataset.yaml\n"
                "Seed: 42. Файл export_validation.json подтверждает техническую проверку.\n"
                "Исключённые копии не экспортируются. Похожие изображения находятся в одном наборе. "
                "Фактические доли могут отличаться из-за группировки дубликатов."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def export_coco(self) -> None:
        if not self.db:
            QMessageBox.information(self, "Нет проекта", "Сначала откройте проект.")
            return
        output, _ = QFileDialog.getSaveFileName(self, "Сохранить COCO JSON", "annotations_coco.json", "JSON (*.json)")
        if not output:
            return
        try:
            count = export_coco(self.db, Path(output))
            self.db.log("Экспорт COCO", f"images={count}; output={output}")
            QMessageBox.information(self, "Экспорт завершён", f"Изображений: {count}\nФайл: {output}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def auto_annotate(self) -> None:
        if not self.db or not self.project_dir or self.current_image_id is None:
            QMessageBox.information(self, "Изображение не выбрано", "Выберите изображение для автоматической разметки.")
            return
        weights = self._get_yolo_weights()
        if not weights:
            return
        confidence, accepted = QInputDialog.getDouble(self, "Параметры модели", "Порог уверенности (confidence):", 0.25, 0.01, 0.99, 2)
        if not accepted:
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            QMessageBox.warning(self, "Не установлен Ultralytics", "Для автоматической разметки активируйте виртуальное окружение и выполните:\n\npip install ultralytics")
            return
        image = self.db.get_image(self.current_image_id)
        if not image:
            return
        path = self.project_dir / image["rel_path"]
        self.statusBar().showMessage("Выполняется предсказание YOLO…")
        try:
            model = YOLO(weights)
            results = model.predict(source=str(path), conf=confidence, verbose=False)
            created = 0
            for result in results:
                names = result.names
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                for box in boxes:
                    cls_index = int(box.cls[0].item())
                    class_name = str(names.get(cls_index, f"class_{cls_index}"))
                    class_id = self.db.add_class(class_name)
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    x_center = ((x1 + x2) / 2) / image["width"]
                    y_center = ((y1 + y2) / 2) / image["height"]
                    width = max(0.0001, (x2 - x1) / image["width"])
                    height = max(0.0001, (y2 - y1) / image["height"])
                    conf = float(box.conf[0].item())
                    self.db.add_annotation(self.current_image_id, class_id, x_center, y_center, width, height, conf, "yolo")
                    created += 1
            self.refresh_classes()
            self.refresh_annotation_table()
            self.statusBar().showMessage(f"Авторазметка завершена: {created} объектов")
            QMessageBox.information(self, "Авторазметка завершена", f"Создано предварительных аннотаций: {created}.\nПроверьте и исправьте их перед экспортом.")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка авторазметки", f"Не удалось выполнить предсказание:\n{exc}")
        finally:
            if self.db:
                self.db.log("Запуск авторазметки YOLO", f"weights={weights}; confidence={confidence}")

    def show_log(self) -> None:
        if not self.db:
            QMessageBox.information(self, "Нет проекта", "Сначала откройте проект.")
            return
        lines = [f"{row['created_at']} — {row['operation']}: {row['details']}" for row in self.db.recent_log(100)]
        QMessageBox.information(self, "Журнал операций", "\n".join(lines) if lines else "Журнал пока пуст.")

    def update_counts(self) -> None:
        if not self.db:
            self.count_label.setText("Изображений: 0 | Аннотаций: 0")
            return
        images = len(self.db.get_images())
        annotations = len(self.db.get_all_annotations())
        excluded = len(self.db.get_exclusions())
        self.count_label.setText(f"Изображений: {images} | Аннотаций: {annotations} | Исключено копий: {excluded}")

    def closeEvent(self, event):  # noqa: N802
        if self._task_worker is not None:
            event.ignore()
            QMessageBox.information(
                self, "Идёт обработка", "Сначала нажмите «Остановить обработку» и дождитесь её завершения."
            )
            return
        self._close_project()
        event.accept()
