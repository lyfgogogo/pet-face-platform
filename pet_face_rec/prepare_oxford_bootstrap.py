"""Download and convert Oxford-IIIT Pet cats into bootstrap training datasets.

This script prepares two cat-specific datasets that fit the current project:

1. `data/petface_detection`
   COCO-style detection data using Oxford annotation boxes as cat-face boxes.
2. `data/petface_cat`
   Cropped cat-face images grouped by breed, used as a bootstrap recognizer
   training set until an individual-identity dataset such as PetFace is ready.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / "dataset_cache"
OXFORD_CACHE_DIR = CACHE_DIR / "oxford"
IMAGES_ARCHIVE = CACHE_DIR / "oxford_images.tar.gz"
ANNOTATIONS_ARCHIVE = CACHE_DIR / "oxford_annotations.tar.gz"
IMAGES_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
ANNOTATIONS_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"


@dataclass(frozen=True)
class OxfordItem:
    stem: str
    breed: str
    image_path: Path
    bbox: tuple[int, int, int, int]


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Using cached archive: {destination}")
        return

    print(f"Downloading {url} -> {destination}")
    with urllib.request.urlopen(url) as response, destination.open("wb") as fh:
        shutil.copyfileobj(response, fh)


def safe_extract(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / f".{archive_path.stem}.extracted"
    if marker.exists():
        print(f"Using extracted dataset: {destination}")
        return

    print(f"Extracting {archive_path} -> {destination}")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(destination)
    marker.write_text("ok", encoding="utf-8")


def read_split_file(path: Path) -> list[str]:
    entries: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        stem, _, species, *_ = line.split()
        if species == "1":
            entries.append(stem)
    return entries


def parse_oxford_items(images_root: Path, annotations_root: Path) -> dict[str, OxfordItem]:
    items: dict[str, OxfordItem] = {}
    for xml_path in sorted((annotations_root / "xmls").glob("*.xml")):
        root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
        filename = root.findtext("filename")
        if not filename:
            continue
        stem = Path(filename).stem
        obj = root.find("object")
        if obj is None:
            continue
        if (obj.findtext("name") or "").strip().lower() != "cat":
            continue
        bbox_node = obj.find("bndbox")
        if bbox_node is None:
            continue
        bbox = (
            int(float(bbox_node.findtext("xmin", "0"))),
            int(float(bbox_node.findtext("ymin", "0"))),
            int(float(bbox_node.findtext("xmax", "0"))),
            int(float(bbox_node.findtext("ymax", "0"))),
        )
        image_path = images_root / filename
        if not image_path.exists():
            continue
        breed = stem.rsplit("_", 1)[0]
        items[stem] = OxfordItem(
            stem=stem,
            breed=breed,
            image_path=image_path,
            bbox=bbox,
        )
    return items


def select_items(
    stems: list[str],
    item_map: dict[str, OxfordItem],
    per_breed_limit: int | None,
) -> list[OxfordItem]:
    counts: dict[str, int] = defaultdict(int)
    selected: list[OxfordItem] = []
    for stem in stems:
        item = item_map.get(stem)
        if item is None:
            continue
        if per_breed_limit is not None and counts[item.breed] >= per_breed_limit:
            continue
        counts[item.breed] += 1
        selected.append(item)
    return selected


def split_items_by_breed(
    items: dict[str, OxfordItem],
    train_per_breed: int,
    val_per_breed: int,
) -> tuple[list[OxfordItem], list[OxfordItem]]:
    grouped: dict[str, list[OxfordItem]] = defaultdict(list)
    for item in items.values():
        grouped[item.breed].append(item)

    train_items: list[OxfordItem] = []
    val_items: list[OxfordItem] = []
    for breed in sorted(grouped):
        breed_items = sorted(grouped[breed], key=lambda value: value.stem)
        train_slice = breed_items[:train_per_breed]
        val_slice = breed_items[train_per_breed : train_per_breed + val_per_breed]
        train_items.extend(train_slice)
        val_items.extend(val_slice)
    return train_items, val_items


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_detection_images(items: list[OxfordItem], destination: Path) -> list[dict[str, object]]:
    destination.mkdir(parents=True, exist_ok=True)
    images: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    for idx, item in enumerate(items, start=1):
        target_path = destination / item.image_path.name
        shutil.copy2(item.image_path, target_path)
        with Image.open(item.image_path) as image:
            width, height = image.size
        x1, y1, x2, y2 = item.bbox
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        images.append(
            {
                "id": idx,
                "file_name": target_path.name,
                "width": width,
                "height": height,
            }
        )
        annotations.append(
            {
                "id": idx,
                "image_id": idx,
                "category_id": 1,
                "bbox": [x1, y1, w, h],
                "area": w * h,
                "iscrowd": 0,
            }
        )
    return [
        {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": 1, "name": "cat_face"}],
        }
    ][0]


def expand_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    pad_x = int((x2 - x1) * padding_ratio)
    pad_y = int((y2 - y1) * padding_ratio)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def build_recognition_dataset(
    train_items: list[OxfordItem],
    val_items: list[OxfordItem],
    destination: Path,
    padding_ratio: float,
) -> dict[str, object]:
    reset_dir(destination)
    class_names = sorted({item.breed for item in train_items + val_items})
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    def save_items(items: list[OxfordItem], split_name: str) -> list[dict[str, object]]:
        split_entries: list[dict[str, object]] = []
        for item in items:
            class_dir = destination / item.breed
            class_dir.mkdir(parents=True, exist_ok=True)
            output_path = class_dir / f"{item.stem}.jpg"
            with Image.open(item.image_path) as image:
                width, height = image.size
                crop_box = expand_bbox(item.bbox, width, height, padding_ratio)
                crop = image.crop(crop_box).convert("RGB")
                crop.save(output_path, quality=95)
            split_entries.append(
                {
                    "path": str(output_path.relative_to(destination)).replace("\\", "/"),
                    "label": class_to_idx[item.breed],
                    "breed": item.breed,
                    "split": split_name,
                }
            )
        return split_entries

    train_entries = save_items(train_items, "train")
    val_entries = save_items(val_items, "val")
    split_payload = {
        "num_classes": len(class_to_idx),
        "class_to_idx": class_to_idx,
        "train": train_entries,
        "val": val_entries,
    }
    (destination / "split.json").write_text(
        json.dumps(split_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (destination / "class_to_idx.json").write_text(
        json.dumps(class_to_idx, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "num_classes": len(class_to_idx),
        "train_samples": len(train_entries),
        "val_samples": len(val_entries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Oxford cats for detector and bootstrap recognizer training."
    )
    parser.add_argument("--train-per-breed", type=int, default=60)
    parser.add_argument("--val-per-breed", type=int, default=20)
    parser.add_argument("--crop-padding", type=float, default=0.12)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        download_file(IMAGES_URL, IMAGES_ARCHIVE)
        download_file(ANNOTATIONS_URL, ANNOTATIONS_ARCHIVE)

    safe_extract(IMAGES_ARCHIVE, OXFORD_CACHE_DIR)
    safe_extract(ANNOTATIONS_ARCHIVE, OXFORD_CACHE_DIR)

    images_root = OXFORD_CACHE_DIR / "images"
    annotations_root = OXFORD_CACHE_DIR / "annotations"
    item_map = parse_oxford_items(images_root, annotations_root)

    train_items, val_items = split_items_by_breed(
        item_map,
        train_per_breed=args.train_per_breed,
        val_per_breed=args.val_per_breed,
    )

    detection_root = DATA_DIR / "petface_detection"
    recognition_root = DATA_DIR / "petface_cat"

    train_images_dir = detection_root / "images" / "train"
    val_images_dir = detection_root / "images" / "val"
    train_ann_dir = detection_root / "annotations"

    reset_dir(train_images_dir)
    reset_dir(val_images_dir)
    train_ann_dir.mkdir(parents=True, exist_ok=True)

    train_coco = copy_detection_images(train_items, train_images_dir)
    val_coco = copy_detection_images(val_items, val_images_dir)
    (train_ann_dir / "train.json").write_text(
        json.dumps(train_coco, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (train_ann_dir / "val.json").write_text(
        json.dumps(val_coco, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    recognition_stats = build_recognition_dataset(
        train_items=train_items,
        val_items=val_items,
        destination=recognition_root,
        padding_ratio=args.crop_padding,
    )

    summary = {
        "detector_train_images": len(train_coco["images"]),
        "detector_val_images": len(val_coco["images"]),
        **recognition_stats,
        "source": "Oxford-IIIT Pet cats",
        "note": "Bootstrap cat weights using breed-supervised face crops.",
    }
    (DATA_DIR / "petface_bootstrap_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
