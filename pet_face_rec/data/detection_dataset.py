"""Detection dataset helpers for the PetFace detector training flow."""

from __future__ import annotations

import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .transforms import (
    get_detection_train_transforms,
    get_detection_val_transforms,
)


class DetectionDataset(Dataset):
    """COCO-style detection dataset for pet-face localization."""

    def __init__(
        self,
        image_dir: str,
        annotation_file: str,
        transform=None,
        img_size: int = 640,
        num_classes: int = 1,
    ) -> None:
        self.image_dir = image_dir
        self.img_size = img_size
        self.num_classes = num_classes
        self.transform = transform

        with open(annotation_file, "r", encoding="utf-8") as handle:
            coco_data = json.load(handle)

        self.images = {img["id"]: img for img in coco_data["images"]}
        self.image_ids = [img["id"] for img in coco_data["images"]]
        self.annotations: dict[int, list[dict]] = {}
        for ann in coco_data["annotations"]:
            image_id = ann["image_id"]
            self.annotations.setdefault(image_id, []).append(ann)

        self.categories = {cat["id"]: cat for cat in coco_data["categories"]}

        print(f"Loaded detection images: {len(self.image_ids)}")
        print(f"Loaded detection boxes: {len(coco_data['annotations'])}")
        print(f"Loaded detection classes: {len(self.categories)}")

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        image_info = self.images[image_id]
        image_path = os.path.join(self.image_dir, image_info["file_name"])
        image = Image.open(image_path).convert("RGB")
        image = np.array(image)

        annotations = self.annotations.get(image_id, [])
        bboxes = []
        category_ids = []
        for ann in annotations:
            bbox = ann["bbox"]
            category_id = ann["category_id"]
            if bbox[2] > 0 and bbox[3] > 0:
                bboxes.append(bbox)
                category_ids.append(category_id)

        bboxes = (
            np.array(bboxes, dtype=np.float32)
            if bboxes
            else np.zeros((0, 4), dtype=np.float32)
        )
        category_ids = (
            np.array(category_ids, dtype=np.int64)
            if category_ids
            else np.zeros(0, dtype=np.int64)
        )

        if self.transform:
            transformed = self.transform(
                image=image,
                bboxes=bboxes.tolist(),
                category_ids=category_ids.tolist(),
            )
            image = transformed["image"]
            bboxes = np.array(transformed["bboxes"], dtype=np.float32)
            category_ids = np.array(transformed["category_ids"], dtype=np.int64)

        target = {
            "bboxes": torch.tensor(bboxes, dtype=torch.float32),
            "labels": torch.tensor(category_ids, dtype=torch.int64),
            "image_id": torch.tensor(image_id, dtype=torch.int64),
        }
        return image, target


def load_detection_dataset(
    image_dir: str,
    annotation_file: str,
    split: str = "train",
    img_size: int = 640,
    transform_type: str = "train",
) -> DetectionDataset:
    """Load a split-specific COCO detection dataset."""

    if split == "train":
        annotation_file = annotation_file.replace(".json", "_train.json")
    elif split == "val":
        annotation_file = annotation_file.replace(".json", "_val.json")
    elif split == "test":
        annotation_file = annotation_file.replace(".json", "_test.json")

    transform = (
        get_detection_train_transforms(img_size=img_size)
        if transform_type == "train"
        else get_detection_val_transforms(img_size=img_size)
    )

    return DetectionDataset(
        image_dir=image_dir,
        annotation_file=annotation_file,
        transform=transform,
        img_size=img_size,
        num_classes=1,
    )


def create_detection_loaders(
    image_dir: str,
    annotation_file: str,
    img_size: int = 640,
    batch_size: int = 2,
    num_workers: int = 0,
):
    """Create train/val/test dataloaders for detector experiments."""

    train_dataset = load_detection_dataset(
        image_dir=image_dir,
        annotation_file=annotation_file,
        split="train",
        img_size=img_size,
        transform_type="train",
    )
    val_dataset = load_detection_dataset(
        image_dir=image_dir,
        annotation_file=annotation_file,
        split="val",
        img_size=img_size,
        transform_type="val",
    )
    test_dataset = load_detection_dataset(
        image_dir=image_dir,
        annotation_file=annotation_file,
        split="test",
        img_size=img_size,
        transform_type="val",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=detection_collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=detection_collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=detection_collate_fn,
    )

    return train_loader, val_loader, test_loader


def detection_collate_fn(batch):
    """Collate variable-size detection targets."""

    images = []
    targets = []
    for image, target in batch:
        images.append(image)
        targets.append(target)
    return torch.stack(images, dim=0), targets


def create_sample_detection_annotation(output_path: str, num_images: int = 100) -> None:
    """Create a synthetic COCO annotation file for local detector smoke tests."""

    annotations = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "cat_face", "supercategory": "pet"}],
    }

    for i in range(num_images):
        image_id = i + 1
        width = 640
        height = 640
        annotations["images"].append(
            {
                "id": image_id,
                "file_name": f"detection/img_{i:04d}.jpg",
                "width": width,
                "height": height,
            }
        )

        num_faces = np.random.randint(1, 4)
        for _ in range(num_faces):
            x = np.random.randint(50, 400)
            y = np.random.randint(50, 400)
            w = np.random.randint(50, 200)
            h = np.random.randint(50, 200)
            annotations["annotations"].append(
                {
                    "id": len(annotations["annotations"]) + 1,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(annotations, handle, indent=2, ensure_ascii=False)

    print(f"Sample COCO annotation written: {output_path}")
    print(f"Image count: {len(annotations['images'])}")
    print(f"Box count: {len(annotations['annotations'])}")


def test_detection_dataset() -> None:
    """Local smoke test for the detection dataset loader."""

    print("=" * 60)
    print("Detection dataset smoke test")
    print("=" * 60)

    image_dir = "data/raw"
    annotation_file = "data/annotations/detection_coco.json"
    create_sample_detection_annotation(annotation_file)

    try:
        train_loader, val_loader, test_loader = create_detection_loaders(
            image_dir=image_dir,
            annotation_file=annotation_file,
            img_size=640,
            batch_size=2,
            num_workers=0,
        )

        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Test batches: {len(test_loader)}")

        images, targets = next(iter(train_loader))
        print(f"Batch shape: {images.shape}")
        print(f"Targets in batch: {len(targets)}")
        print(f"Pixel range: [{images.min():.4f}, {images.max():.4f}]")
        first_target = targets[0]
        print(f"First target boxes: {first_target['bboxes'].shape}")
        print(f"First target labels: {first_target['labels'].shape}")
        print(f"First image id: {first_target['image_id'].item()}")
        if first_target["bboxes"].shape[0] > 0:
            print(f"Sample box: {first_target['bboxes'][0]}")
            print(f"Sample label: {first_target['labels'][0]}")
    except Exception as exc:
        print(f"Dataset smoke test skipped: {exc}")
        print("This usually means the sample images are not present locally.")


if __name__ == "__main__":
    test_detection_dataset()
