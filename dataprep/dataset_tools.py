"""Dataset quality audit, exact/perceptual duplicates, and split grouping.

No files are changed or deleted by these routines. Pillow is the only image dependency.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError


class AuditCancelled(Exception):
    """Raised when the user cancels a dataset audit."""


def perceptual_hash(path: Path) -> int:
    """64-bit difference hash; suitable for finding candidates, not definitive duplicates."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(image.get_flattened_data() if hasattr(image, "get_flattened_data") else image.getdata())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | int(pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return value


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _UnionFind:
    def __init__(self, values):
        self.parent = {item: item for item in values}

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def merge(self, a, b):
        x, y = self.find(a), self.find(b)
        if x != y:
            self.parent[max(x, y)] = min(x, y)

    def groups(self):
        groups = defaultdict(list)
        for item in self.parent:
            groups[self.find(item)].append(item)
        return [sorted(group) for group in groups.values()]


def find_duplicate_groups(
    images: list[dict], project_dir: Path, *, threshold: int = 4,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Return exact and visually similar (dHash) candidate groups.

    Pairwise Hamming comparisons are O(n²); this is aimed at local, modest datasets.
    Potential false positives are possible: never automatically delete candidates.
    """
    if not 0 <= threshold <= 64:
        raise ValueError("threshold должен быть от 0 до 64")
    rows = sorted(images, key=lambda im: im["id"])
    parent = _UnionFind([im["id"] for im in rows])
    hashes = {}
    brightness = {}
    by_sha = defaultdict(list)
    errors = []
    names = {im["id"]: im["filename"] for im in rows}
    for index, im in enumerate(rows, 1):
        if cancelled and cancelled():
            raise AuditCancelled()
        path = project_dir / im["rel_path"]
        if path.is_file():
            try:
                by_sha[file_sha256(path)].append(im["id"])
                hashes[im["id"]] = perceptual_hash(path)
                with Image.open(path) as opened:
                    small = ImageOps.exif_transpose(opened).convert("RGB").resize((8, 8))
                    brightness[im["id"]] = ImageStat.Stat(small).mean
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                errors.append(f"{im['filename']}: не удалось прочитать изображение ({exc})")
        if progress:
            progress(index, len(rows))
    exact_ids = set()
    exact_groups = []
    for identical in by_sha.values():
        if len(identical) > 1:
            identical = sorted(identical)
            exact_groups.append(identical)
            exact_ids.update(identical)
            for image_id in identical[1:]:
                parent.merge(identical[0], image_id)
    # Compare all readable images; identical file groups are already joined.
    keys = sorted(hashes)
    similar_pairs = []
    for i, one in enumerate(keys):
        if cancelled and cancelled():
            raise AuditCancelled()
        for two in keys[i+1:]:
            difference = (hashes[one] ^ hashes[two]).bit_count()
            colors_close = max(abs(a - b) for a, b in zip(brightness[one], brightness[two])) <= 25
            if difference <= threshold and colors_close and not any(one in g and two in g for g in exact_groups):
                parent.merge(one, two)
                similar_pairs.append({"a_id": one, "b_id": two, "distance": difference})
    groups = [g for g in parent.groups() if len(g) > 1]
    return {
        "threshold": threshold,
        "exact_groups": [dict(image_ids=g, filenames=[names[i] for i in g]) for g in sorted(exact_groups)],
        "similar_pairs": [dict(**p, a=names[p["a_id"]], b=names[p["b_id"]]) for p in similar_pairs],
        "candidate_groups": [dict(image_ids=g, filenames=[names[i] for i in g]) for g in sorted(groups)],
        "unreadable_files": errors,
        "all_groups": parent.groups(),  # Used to keep duplicates in the same split.
    }


def build_quality_report(
    images: list[dict], annotations: list[dict], project_dir: Path,
    *, progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    threshold: int = 4,
) -> dict:
    """Build a JSON-serializable report, including potential duplicates."""
    counts = Counter(ann["class_name"] for ann in annotations)
    by_image = Counter(ann["image_id"] for ann in annotations)
    warnings = []
    empty = []
    size_mismatch = []
    for im in images:
        if not by_image[im["id"]]:
            empty.append(im["filename"])
            # Empty images are not automatically errors; they may be negatives.
        path = project_dir / im["rel_path"]
        if not path.is_file():
            warnings.append(f"{im['filename']}: файл изображения отсутствует")
        if im["width"] <= 0 or im["height"] <= 0:
            warnings.append(f"{im['filename']}: неверные размеры изображения")
        if path.is_file():
            try:
                with Image.open(path) as opened:
                    actual_width, actual_height = opened.size
                if (actual_width, actual_height) != (im["width"], im["height"]):
                    size_mismatch.append(im["filename"])
                    warnings.append(f"{im['filename']}: размеры файла не совпадают с базой данных")
            except (OSError, UnidentifiedImageError):
                pass  # Reported as unreadable by find_duplicate_groups.
    bad_boxes = []
    tiny_boxes = []
    invalid_confidence = []
    for ann in annotations:
        x, y, w, h = [ann[k] for k in ("x_center", "y_center", "width", "height")]
        if (not all(map(math.isfinite, (x, y, w, h))) or w <= 0 or h <= 0
                or x-w/2 < -1e-6 or y-h/2 < -1e-6
                or x+w/2 > 1+1e-6 or y+h/2 > 1+1e-6):
            bad_boxes.append(ann["id"])
            warnings.append(f"Аннотация #{ann['id']}: рамка выходит за границы или имеет неверный размер")
        elif w * h < 0.0001:
            tiny_boxes.append(ann["id"])
            warnings.append(f"Аннотация #{ann['id']}: очень маленькая рамка")
        confidence = ann.get("confidence")
        if confidence is not None and (not math.isfinite(confidence) or not 0 <= confidence <= 1):
            invalid_confidence.append(ann["id"])
            warnings.append(f"Аннотация #{ann['id']}: уверенность модели вне диапазона 0…1")
    duplicates = find_duplicate_groups(images, project_dir, threshold=threshold,
                                       progress=progress, cancelled=cancelled)
    warnings.extend(duplicates["unreadable_files"])
    for group in duplicates["candidate_groups"]:
        warnings.append("Потенциальные дубликаты: " + ", ".join(group["filenames"]))
    # Internal grouping is not needed in a saved report (but kept in memory for export).
    duplicates.pop("all_groups", None)
    dominant_class = max(counts, key=counts.get) if counts else None
    majority_share = (counts[dominant_class] / len(annotations)) if dominant_class else 0.0
    if len(annotations) >= 5 and majority_share >= 0.7:
        warnings.append(f"Дисбаланс классов: {dominant_class} — {majority_share:.1%} объектов")
    return {
        "images": len(images), "annotations": len(annotations),
        "annotated_images": len(images) - len(empty), "empty_images": len(empty),
        "empty_image_filenames": empty,
        "classes": dict(sorted(counts.items())),
        "invalid_boxes": bad_boxes, "tiny_boxes": tiny_boxes,
        "invalid_confidence": invalid_confidence,
        "image_size_mismatch": size_mismatch,
        "class_balance": {"dominant_class": dominant_class, "majority_share": round(majority_share, 4)},
        "duplicates": duplicates,
        "warnings": warnings,
        "note": "Пустые изображения могут быть допустимыми негативными примерами. "
                "Визуально похожие файлы — только кандидаты, требующие ручной проверки.",
    }
