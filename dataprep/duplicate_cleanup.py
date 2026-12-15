"""Reversible, exact-byte duplicate consolidation for DataPrep Studio.

No image or original annotation is deleted. Only SHA-256 identical files can
be consolidated automatically. Perceptual near-matches remain review-only.
"""
from __future__ import annotations


from .database import ProjectDatabase
from .dataset_tools import file_sha256, find_duplicate_groups


def _iou(a: dict, b: dict) -> float:
    ax1 = a["x_center"] - a["width"] / 2
    ay1 = a["y_center"] - a["height"] / 2
    ax2 = a["x_center"] + a["width"] / 2
    ay2 = a["y_center"] + a["height"] / 2
    bx1 = b["x_center"] - b["width"] / 2
    by1 = b["y_center"] - b["height"] / 2
    bx2 = b["x_center"] + b["width"] / 2
    by2 = b["y_center"] + b["height"] / 2
    area = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - area
    return area / union if union > 0 else 0.0


def _prefer_image(image_id: int, annotations: list[dict]) -> tuple:
    # Prioritize manually reviewed edits over blindly choosing the lowest ID.
    manual = sum(a["source"] == "manual" for a in annotations)
    edited = sum(a["source"] not in ("yolo", "augmentation") for a in annotations)
    return (manual, edited, len(annotations), -image_id)


def _group_plan(db: ProjectDatabase, image_ids: list[int]) -> dict:
    images = {row["id"]: row for row in db.get_images()}
    image_ids = sorted(set(image_ids))
    if len(image_ids) < 2 or any(i not in images for i in image_ids):
        raise ValueError("Группа содержит отсутствующие или уже исключённые изображения")
    by_id = {image_id: db.get_annotations(image_id) for image_id in image_ids}
    kept_id = max(image_ids, key=lambda i: _prefer_image(i, by_id[i]))
    excluded_ids = [i for i in image_ids if i != kept_id]
    accumulated = list(by_id[kept_id])
    to_copy = []
    skipped = 0
    conflicts = []
    for image_id in excluded_ids:
        for ann in by_id[image_id]:
            same = [a for a in accumulated if a["class_id"] == ann["class_id"] and _iou(a, ann) >= .90]
            if same:
                skipped += 1
                continue
            inconsistent = [a for a in accumulated if a["class_id"] != ann["class_id"] and _iou(a, ann) >= .90]
            if inconsistent:
                conflicts.append(f"#{ann['id']}: класс '{ann['class_name']}' конфликтует с '{inconsistent[0]['class_name']}'")
                continue
            accumulated.append(ann)
            to_copy.append((image_id, ann))
    return {
        "image_ids": image_ids, "kept_id": kept_id, "excluded_ids": excluded_ids,
        "kept_name": images[kept_id]["filename"],
        "excluded_names": [images[i]["filename"] for i in excluded_ids],
        "copy_count": len(to_copy), "skipped_overlaps": skipped,
        "conflicts": conflicts, "_copies": to_copy,
    }


def preview_exact_cleanup(db: ProjectDatabase, duplicate_info: dict | None = None) -> dict:
    """Preview conservative groups and the annotation-transfer impact."""
    images = db.get_images()
    if duplicate_info is None:
        duplicate_info = find_duplicate_groups(images, db.project_dir)
    plans = [_group_plan(db, row["image_ids"]) for row in duplicate_info["exact_groups"]]
    # Internal annotation references aren't needed in the UI or serialized preview.
    for plan in plans:
        plan.pop("_copies")
    return {
        "active_images": len(images), "groups": plans,
        "near_match_pairs": len(duplicate_info["similar_pairs"]),
        "unreadable_files": duplicate_info["unreadable_files"],
        "already_excluded": len(db.get_exclusions()),
    }


def apply_exact_cleanup(db: ProjectDatabase, selected_groups: list[list[int]]) -> dict:
    """Exclude selected exact duplicates, copy distinct labels, preserve originals.

    Entire update is SQLite-atomic; no image files are modified or deleted.
    A DB backup is produced before changing any active set.
    """
    if not selected_groups:
        raise ValueError("Не выбрано ни одной группы")
    groups = [sorted(set(map(int, group))) for group in selected_groups]
    if any(len(g) < 2 for g in groups):
        raise ValueError("Каждая группа должна содержать минимум два изображения")
    flat = [i for group in groups for i in group]
    if len(set(flat)) != len(flat):
        raise ValueError("Изображение не может находиться в нескольких группах")
    images = {image["id"]: image for image in db.get_images()}
    plans = []
    for group in groups:
        if any(image_id not in images for image_id in group):
            raise ValueError("Состав группы изменился. Запустите предварительную проверку ещё раз")
        # Re-hash every group just before applying; never trust a stale preview.
        digest = set()
        for image_id in group:
            image_path = db.project_dir / images[image_id]["rel_path"]
            if not image_path.is_file():
                raise FileNotFoundError(f"Файл отсутствует: {image_path}")
            digest.add(file_sha256(image_path))
        if len(digest) != 1:
            raise ValueError(f"Группа {group}: изображения больше не совпадают по SHA-256")
        plan = _group_plan(db, group)
        if plan["conflicts"]:
            raise ValueError(f"Группа {group}: противоречивые классы у одной рамки. "
                             "Сначала исправьте разметку вручную")
        plans.append(plan)

    backup = db.backup_database("before_cleanup")
    excluded_total = 0
    copied_total = 0
    skipped_total = 0
    with db.connection:
        for plan in plans:
            keeper = plan["kept_id"]
            for source_image_id, ann in plan["_copies"]:
                result = db.connection.execute(
                    """INSERT INTO annotations
                       (image_id, class_id, x_center, y_center, width, height, confidence, source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (keeper, ann["class_id"], ann["x_center"], ann["y_center"],
                     ann["width"], ann["height"], ann["confidence"], ann["source"]),
                )
                db.connection.execute(
                    """INSERT INTO duplicate_annotation_transfers
                       (original_annotation_id, copied_annotation_id, kept_image_id)
                       VALUES (?, ?, ?)""", (ann["id"], result.lastrowid, keeper),
                )
                copied_total += 1
            for image_id in plan["excluded_ids"]:
                db.connection.execute(
                    "INSERT INTO image_exclusions(image_id, kept_image_id) VALUES (?, ?)",
                    (image_id, keeper),
                )
                excluded_total += 1
            skipped_total += plan["skipped_overlaps"]
        db.connection.execute("INSERT INTO operation_log(operation, details) VALUES (?, ?)",
                              ("Очистка точных дубликатов",
                               f"groups={len(plans)}; excluded={excluded_total}; "
                               f"copied_boxes={copied_total}; backup={backup}"))
    return {
        "groups": len(plans), "excluded_images": excluded_total,
        "copied_annotations": copied_total, "overlapping_annotations": skipped_total,
        "backup_path": str(backup),
        "remaining_active_images": len(db.get_images()),
        "note": "Исходные изображения и аннотации не удалены; исключения обратимы.",
    }
