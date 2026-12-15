from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

from .database import ProjectDatabase


def plan_split(images: list[dict], groups: list[list[int]],
               train_ratio: float, val_ratio: float, test_ratio: float,
               seed: int = 42) -> dict[int, str]:
    """Split images without separating duplicate candidate groups.

    Requested proportions are approximate if groups have several images.
    """
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    if any(not 0 <= v <= 1 for v in ratios.values()) or abs(sum(ratios.values()) - 1) > 1e-6:
        raise ValueError("Доли train/val/test должны быть от 0 до 1 и в сумме давать 1")
    image_ids = {im["id"] for im in images}
    seen = set()
    clean_groups = []
    for group in groups:
        selected = sorted(set(group) & image_ids)
        if selected:
            if seen.intersection(selected):
                raise ValueError("Группы дубликатов пересекаются")
            seen.update(selected)
            clean_groups.append(selected)
    clean_groups.extend([[image_id] for image_id in sorted(image_ids - seen)])
    rng = random.Random(seed)
    rng.shuffle(clean_groups)
    clean_groups.sort(key=len, reverse=True)  # stable: randomizes equal-sized groups
    targets = {part: len(images) * ratio for part, ratio in ratios.items()}
    counts = {part: 0 for part in ratios}
    allowed = [part for part, ratio in ratios.items() if ratio > 0]
    mapping = {}
    for index, group in enumerate(clean_groups):
        empty = [part for part in allowed if counts[part] == 0]
        remaining_groups = len(clean_groups) - index
        candidates = empty if remaining_groups <= len(empty) else allowed
        part = max(candidates, key=lambda name: (targets[name] - counts[name], -counts[name]))
        for image_id in group:
            mapping[image_id] = part
        counts[part] += len(group)
    return mapping


def validate_yolo_export(export_dir: Path, *, expected_images: int | None = None) -> dict:
    """Inspect a staged/final YOLO dataset for label and split consistency."""
    from .dataset_tools import file_sha256

    export_dir = Path(export_dir)
    manifest = json.loads((export_dir / "split_manifest.json").read_text(encoding="utf-8"))
    parts = ("train", "val", "test")
    issues = []
    per_part = {}
    image_hash_split = {}
    class_count = len(manifest["class_names"])
    images_seen = set()
    for part in parts:
        img_dir = export_dir / "images" / part
        label_dir = export_dir / "labels" / part
        actual_images = {p.name for p in img_dir.iterdir() if p.is_file()}
        expected = {row["export_name"] for row in manifest["images"] if row["split"] == part}
        missing = expected - actual_images
        unexpected = actual_images - expected
        if missing or unexpected:
            issues.append(f"{part}: нет изображений: {sorted(missing)}; лишние: {sorted(unexpected)}")
        expected_labels = {Path(n).stem + ".txt" for n in expected}
        actual_labels = {p.name for p in label_dir.iterdir() if p.is_file()}
        if expected_labels != actual_labels:
            issues.append(f"{part}: не совпадает набор label-файлов")
        for name in sorted(expected & actual_images):
            if name in images_seen:
                issues.append(f"Повторное имя файла: {name}")
            images_seen.add(name)
            sha = file_sha256(img_dir / name)
            if sha in image_hash_split and image_hash_split[sha] != part:
                issues.append(f"Утечка точного дубликата между {image_hash_split[sha]} и {part}: {name}")
            image_hash_split[sha] = part
            label = label_dir / (Path(name).stem + ".txt")
            if not label.exists():
                continue
            for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                fields = line.split()
                if len(fields) != 5:
                    issues.append(f"{part}/{label.name}:{line_number} — ожидалось 5 полей")
                    continue
                try:
                    class_index = int(fields[0])
                    x, y, w, h = [float(f) for f in fields[1:]]
                    import math
                    ok = (0 <= class_index < class_count and all(map(math.isfinite, (x, y, w, h)))
                          and 0 < w <= 1 and 0 < h <= 1
                          and x-w/2 >= -1e-5 and y-h/2 >= -1e-5
                          and x+w/2 <= 1+1e-5 and y+h/2 <= 1+1e-5)
                    if not ok:
                        issues.append(f"{part}/{label.name}:{line_number} — неверная рамка")
                except ValueError:
                    issues.append(f"{part}/{label.name}:{line_number} — неверное число")
        per_part[part] = {"images": len(actual_images), "labels": len(actual_labels)}
    expected_count = expected_images if expected_images is not None else len(manifest["images"])
    if len(images_seen) != expected_count:
        issues.append(f"Ожидалось {expected_count} изображений, найдено {len(images_seen)}")
    return {"valid": not issues, "issues": issues, "counts": per_part,
            "images_checked": len(images_seen),
            "exact_duplicates_across_splits": any("Утечка точного дубликата" in v for v in issues),
            "note": "Гарантируется лишь отсутствие байтово-идентичных файлов между выборками; "
                    "это не проверка точности YOLO или полноты ручной разметки."}


def export_yolo(db: ProjectDatabase, output_dir: Path,
                train_ratio: float = 0.7, val_ratio: float = 0.2,
                test_ratio: float = 0.1, seed: int = 42) -> int:
    """Export active images in three splits via staging and validate before publish."""
    import math
    import tempfile
    from PIL import Image
    from .dataset_tools import find_duplicate_groups

    output_dir = Path(output_dir)
    images = db.get_images()
    classes = db.get_classes()
    if not images:
        raise ValueError("В проекте нет активных изображений для экспорта")
    if output_dir.exists():
        raise ValueError(f"Папка экспорта уже существует: {output_dir}. Выберите новую папку")
    missing = [im["filename"] for im in images if not (db.project_dir / im["rel_path"]).is_file()]
    if missing:
        raise FileNotFoundError("В проекте отсутствуют файлы: " + ", ".join(missing[:5]))
    for im in images:
        with Image.open(db.project_dir / im["rel_path"]) as opened:
            if opened.size != (im["width"], im["height"]):
                raise ValueError(f"Размер изображения {im['filename']} не совпадает с SQLite")
    annotations = db.get_all_annotations()
    for ann in annotations:
        x, y, w, h = [float(ann[k]) for k in ("x_center", "y_center", "width", "height")]
        if not (all(map(math.isfinite, (x, y, w, h))) and 0 < w <= 1 and 0 < h <= 1
                and x-w/2 >= -1e-6 and y-h/2 >= -1e-6
                and x+w/2 <= 1+1e-6 and y+h/2 <= 1+1e-6):
            raise ValueError(f"Некорректная рамка #{ann['id']}. Сначала исправьте её")
    duplicate_info = find_duplicate_groups(images, db.project_dir)
    split = plan_split(images, duplicate_info["all_groups"], train_ratio, val_ratio, test_ratio, seed)
    class_ids = {row["id"]: index for index, row in enumerate(classes)}
    by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in annotations:
        by_image.setdefault(ann["image_id"], []).append(ann)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}_building_", dir=output_dir.parent))
    try:
        for part in ("train", "val", "test"):
            (staging / "images" / part).mkdir(parents=True)
            (staging / "labels" / part).mkdir(parents=True)
        manifest = []
        for image in images:
            source = db.project_dir / image["rel_path"]
            part = split[image["id"]]
            destination_name = f"{image['id']}_{source.name}"
            shutil.copy2(source, staging / "images" / part / destination_name)
            label_path = staging / "labels" / part / (Path(destination_name).stem + ".txt")
            lines = [
                f"{class_ids[ann['class_id']]} {ann['x_center']:.6f} {ann['y_center']:.6f} "
                f"{ann['width']:.6f} {ann['height']:.6f}"
                for ann in by_image.get(image["id"], [])
            ]
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            manifest.append({"image_id": image["id"], "original": image["rel_path"],
                             "export_name": destination_name, "split": part})
        yaml_lines = [f"path: {json.dumps(str(output_dir.resolve()), ensure_ascii=False)}",
                      "train: images/train", "val: images/val", "test: images/test", "names:"]
        for index, cls in enumerate(classes):
            yaml_lines.append(f"  {index}: {json.dumps(cls['name'], ensure_ascii=False)}")
        (staging / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
        (staging / "split_manifest.json").write_text(json.dumps({
            "seed": seed,
            "ratios_requested": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
            "counts_actual": {part: sum(i["split"] == part for i in manifest) for part in ("train", "val", "test")},
            "excluded_duplicate_images": len(db.get_exclusions()),
            "class_names": [cls["name"] for cls in classes],
            "duplicate_candidate_groups": duplicate_info["candidate_groups"],
            "images": manifest,
            "note": "Исключённые копии не экспортируются. Похожие изображения сохраняются в одном "
                    "наборе. Доли приблизительные при группировке."
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        verification = validate_yolo_export(staging, expected_images=len(images))
        (staging / "export_validation.json").write_text(
            json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
        if not verification["valid"]:
            raise ValueError("Экспорт не прошёл проверку: " + "; ".join(verification["issues"][:8]))
        if output_dir.exists():
            raise FileExistsError(f"Папка {output_dir} была создана во время экспорта")
        staging.rename(output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return len(images)


def export_coco(db: ProjectDatabase, output_file: Path) -> int:
    """Export project annotations to COCO object-detection JSON."""
    output_file = Path(output_file)
    images = db.get_images()
    classes = db.get_classes()
    if not images:
        raise ValueError("В проекте нет изображений для экспорта")

    category_id = {cls["id"]: index + 1 for index, cls in enumerate(classes)}
    coco_images = []
    image_id_map: dict[int, int] = {}
    coco_image_dir = output_file.parent / f"{output_file.stem}_images"
    coco_image_dir.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images, start=1):
        image_id_map[image["id"]] = index
        source = db.project_dir / image["rel_path"]
        export_name = f"{index}_{Path(image['filename']).name}"
        if source.exists():
            shutil.copy2(source, coco_image_dir / export_name)
        coco_images.append({
            "id": index,
            "file_name": f"{coco_image_dir.name}/{export_name}",
            "width": image["width"],
            "height": image["height"],
        })

    coco_annotations = []
    for index, ann in enumerate(db.get_all_annotations(), start=1):
        image = db.get_image(ann["image_id"])
        if not image:
            continue
        width_px = ann["width"] * image["width"]
        height_px = ann["height"] * image["height"]
        x = ann["x_center"] * image["width"] - width_px / 2
        y = ann["y_center"] * image["height"] - height_px / 2
        coco_annotations.append({
            "id": index,
            "image_id": image_id_map[ann["image_id"]],
            "category_id": category_id[ann["class_id"]],
            "bbox": [round(x, 3), round(y, 3), round(width_px, 3), round(height_px, 3)],
            "area": round(width_px * height_px, 3),
            "iscrowd": 0,
        })

    payload = {
        "info": {"description": "DataPrep Studio dataset", "version": "1.0"},
        "licenses": [],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [
            {"id": index + 1, "name": cls["name"], "supercategory": ""}
            for index, cls in enumerate(classes)
        ],
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(coco_images)
