from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class ProjectDatabase:
    """SQLite storage for project images, classes, annotations, and operation log."""

    def __init__(self, project_dir: Path):
        self.project_dir = Path(project_dir)
        self.db_path = self.project_dir / "project.db"
        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        with self.connection:
            self.connection.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS classes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    rel_path TEXT NOT NULL UNIQUE,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS annotations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
                    class_id INTEGER NOT NULL REFERENCES classes(id),
                    x_center REAL NOT NULL CHECK(x_center >= 0 AND x_center <= 1),
                    y_center REAL NOT NULL CHECK(y_center >= 0 AND y_center <= 1),
                    width REAL NOT NULL CHECK(width > 0 AND width <= 1),
                    height REAL NOT NULL CHECK(height > 0 AND height <= 1),
                    confidence REAL,
                    source TEXT NOT NULL DEFAULT 'manual'
                );
                CREATE TABLE IF NOT EXISTS image_exclusions (
                    image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
                    kept_image_id INTEGER NOT NULL REFERENCES images(id),
                    excluded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS duplicate_annotation_transfers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_annotation_id INTEGER REFERENCES annotations(id) ON DELETE SET NULL,
                    copied_annotation_id INTEGER REFERENCES annotations(id) ON DELETE SET NULL,
                    kept_image_id INTEGER NOT NULL REFERENCES images(id)
                );
                CREATE TABLE IF NOT EXISTS operation_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    operation TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            self.connection.execute("INSERT OR IGNORE INTO classes(name) VALUES (?)", ("object",))

    def add_class(self, name: str) -> int:
        name = name.strip()
        if not name:
            raise ValueError("Имя класса не может быть пустым")
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO classes(name) VALUES (?)", (name,))
            row = self.connection.execute("SELECT id FROM classes WHERE name = ?", (name,)).fetchone()
        return int(row["id"])

    def get_classes(self) -> list[dict[str, Any]]:
        rows = self.connection.execute("SELECT id, name FROM classes ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    def add_image(self, filename: str, rel_path: str, width: int, height: int) -> int:
        with self.connection:
            cursor = self.connection.execute(
                "INSERT INTO images(filename, rel_path, width, height) VALUES (?, ?, ?, ?)",
                (filename, rel_path, int(width), int(height)),
            )
        self.log("Импорт изображения", rel_path)
        return int(cursor.lastrowid)

    def get_images(self, *, include_excluded: bool = False) -> list[dict[str, Any]]:
        """Active images by default; exclude-only cleanup never destroys originals."""
        predicate = "" if include_excluded else " WHERE NOT EXISTS (SELECT 1 FROM image_exclusions e WHERE e.image_id = images.id)"
        rows = self.connection.execute("SELECT * FROM images" + predicate + " ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    def get_exclusions(self) -> list[dict[str, Any]]:
        rows = self.connection.execute("""SELECT e.*, i.filename, i.rel_path, k.filename AS kept_filename
                 FROM image_exclusions e
                 JOIN images i ON i.id = e.image_id
                 JOIN images k ON k.id = e.kept_image_id ORDER BY e.image_id""").fetchall()
        return [dict(row) for row in rows]

    def backup_database(self, reason: str = "before_dedup") -> Path:
        """Consistent SQLite backup before each change to the active dataset."""
        import datetime
        import uuid
        folder = self.project_dir / "backups"
        folder.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = folder / f"project_{reason}_{timestamp}_{uuid.uuid4().hex[:6]}.db"
        with sqlite3.connect(backup_path) as backup:
            self.connection.backup(backup)
        return backup_path

    def restore_all_exclusions(self) -> int:
        """Restore original images to the active view, leaving all annotation history intact."""
        with self.connection:
            count = self.connection.execute("SELECT COUNT(*) FROM image_exclusions").fetchone()[0]
            self.connection.execute("DELETE FROM image_exclusions")
            self.connection.execute("INSERT INTO operation_log(operation, details) VALUES (?, ?)",
                                    ("Восстановлены исключённые изображения", f"count={count}"))
        return int(count)

    def get_image(self, image_id: int) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        return dict(row) if row else None

    def update_image_path(self, image_id: int, filename: str, rel_path: str, width: int, height: int) -> None:
        with self.connection:
            self.connection.execute(
                "UPDATE images SET filename = ?, rel_path = ?, width = ?, height = ? WHERE id = ?",
                (filename, rel_path, int(width), int(height), image_id),
            )
        self.log("Предобработка изображения", rel_path)

    def add_annotation(
        self,
        image_id: int,
        class_id: int,
        x_center: float,
        y_center: float,
        width: float,
        height: float,
        confidence: float | None = None,
        source: str = "manual",
    ) -> int:
        # Clamp floating point noise at image borders; reject degenerate boxes.
        x_center = min(1.0, max(0.0, float(x_center)))
        y_center = min(1.0, max(0.0, float(y_center)))
        width = min(1.0, max(0.0001, float(width)))
        height = min(1.0, max(0.0001, float(height)))
        with self.connection:
            cursor = self.connection.execute(
                """INSERT INTO annotations
                   (image_id, class_id, x_center, y_center, width, height, confidence, source)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (image_id, class_id, x_center, y_center, width, height, confidence, source),
            )
        self.log("Добавлена аннотация", f"image_id={image_id}; source={source}")
        return int(cursor.lastrowid)

    def add_yolo_predictions(self, image_id: int, detections: list[dict[str, Any]],
                             *, only_if_empty: bool = True) -> int:
        """Atomically write model predictions, preserving existing human edits.

        If the image is already annotated, no detection is added.
        """
        created = 0
        with self.connection:
            image = self.connection.execute(
                "SELECT id FROM images WHERE id = ?", (image_id,)
            ).fetchone()
            if image is None:
                raise ValueError(f"Изображение #{image_id} не найдено")
            if only_if_empty and self.connection.execute(
                "SELECT 1 FROM annotations WHERE image_id = ? LIMIT 1", (image_id,)
            ).fetchone():
                return 0
            for ann in detections:
                name = str(ann["class_name"]).strip()
                if not name:
                    continue
                x, y = float(ann["x_center"]), float(ann["y_center"])
                w, h = float(ann["width"]), float(ann["height"])
                conf = float(ann["confidence"])
                if not (0 <= conf <= 1 and 0 < w <= 1 and 0 < h <= 1
                        and x-w/2 >= -1e-6 and y-h/2 >= -1e-6
                        and x+w/2 <= 1+1e-6 and y+h/2 <= 1+1e-6):
                    continue
                self.connection.execute("INSERT OR IGNORE INTO classes(name) VALUES (?)", (name,))
                class_id = self.connection.execute(
                    "SELECT id FROM classes WHERE name = ?", (name,)
                ).fetchone()["id"]
                self.connection.execute(
                    """INSERT INTO annotations
                       (image_id, class_id, x_center, y_center, width, height, confidence, source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, 'yolo')""",
                    (image_id, class_id, x, y, w, h, conf),
                )
                created += 1
            self.connection.execute("INSERT INTO operation_log(operation, details) VALUES (?, ?)",
                                    ("Пакетная YOLO-разметка изображения", f"image_id={image_id}; objects={created}"))
        return created

    def get_annotations(self, image_id: int) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """SELECT a.*, c.name AS class_name
               FROM annotations a JOIN classes c ON c.id = a.class_id
               WHERE a.image_id = ? ORDER BY a.id""",
            (image_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_all_annotations(self, *, include_excluded: bool = False) -> list[dict[str, Any]]:
        filter_clause = "" if include_excluded else "WHERE NOT EXISTS (SELECT 1 FROM image_exclusions e WHERE e.image_id = a.image_id)"
        rows = self.connection.execute(
            """SELECT a.*, c.name AS class_name
               FROM annotations a JOIN classes c ON c.id = a.class_id """ + filter_clause +
            " ORDER BY a.image_id, a.id"
        ).fetchall()
        return [dict(row) for row in rows]

    def update_annotation_box(self, annotation_id: int, x: float, y: float, w: float, h: float) -> None:
        if w <= 0 or h <= 0 or x-w/2 < -1e-7 or y-h/2 < -1e-7 or x+w/2 > 1+1e-7 or y+h/2 > 1+1e-7:
            raise ValueError("Рамка должна находиться внутри изображения")
        with self.connection:
            self.connection.execute(
                "UPDATE annotations SET x_center=?, y_center=?, width=?, height=? WHERE id=?",
                (x, y, w, h, annotation_id))
        self.log("Изменена рамка", f"annotation_id={annotation_id}")

    def delete_annotation(self, annotation_id: int) -> None:
        with self.connection:
            self.connection.execute("DELETE FROM annotations WHERE id = ?", (annotation_id,))
        self.log("Удалена аннотация", f"annotation_id={annotation_id}")

    def clone_annotations_for_flip(self, source_image_id: int, target_image_id: int) -> None:
        rows = self.get_annotations(source_image_id)
        with self.connection:
            for ann in rows:
                self.connection.execute(
                    """INSERT INTO annotations
                       (image_id, class_id, x_center, y_center, width, height, confidence, source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (target_image_id, ann["class_id"], 1.0 - ann["x_center"], ann["y_center"],
                     ann["width"], ann["height"], ann["confidence"], "augmentation"),
                )
        self.log("Создана аугментированная копия", f"source_image_id={source_image_id}")

    def log(self, operation: str, details: str = "") -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO operation_log(operation, details) VALUES (?, ?)",
                (operation, details),
            )

    def recent_log(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM operation_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        self.connection.close()
