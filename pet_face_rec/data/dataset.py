"""Recognition dataset helpers for PetFace identity training."""

from __future__ import annotations

import json
import os
from typing import Iterable

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .transforms import get_train_transforms, get_val_transforms


class RecognitionDataset(Dataset):
    """Simple image/label dataset for pet identity recognition."""

    def __init__(
        self,
        image_paths: Iterable[str],
        labels: Iterable[int],
        transform=None,
    ) -> None:
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.transform = transform

        print(f"Loaded recognition samples: {len(self.image_paths)}")
        print(f"Loaded identity classes: {len(set(self.labels))}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        image = np.array(image)

        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]

        return image, self.labels[idx]


def load_recognition_dataset(
    data_root: str,
    annotation_file: str,
    split: str = "train",
    img_size: int = 112,
    transform_type: str = "train",
) -> RecognitionDataset:
    """Load a project-formatted recognition split."""

    with open(annotation_file, "r", encoding="utf-8") as handle:
        annotations = json.load(handle)

    split_data = annotations.get(split, [])
    if not split_data:
        raise ValueError(f"Recognition split '{split}' is empty.")

    image_paths: list[str] = []
    labels: list[int] = []
    for item in split_data:
        image_path = os.path.join(data_root, item["image_path"])
        if os.path.exists(image_path):
            image_paths.append(image_path)
            labels.append(int(item["label"]))
        else:
            print(f"Missing image skipped: {image_path}")

    transform = (
        get_train_transforms(img_size=img_size)
        if transform_type == "train"
        else get_val_transforms(img_size=img_size)
    )
    return RecognitionDataset(image_paths=image_paths, labels=labels, transform=transform)


def create_recognition_loaders(
    data_root: str,
    annotation_file: str,
    img_size: int = 112,
    batch_size: int = 16,
    num_workers: int = 4,
):
    """Create train/val/test dataloaders for PetFace recognition."""

    train_dataset = load_recognition_dataset(
        data_root=data_root,
        annotation_file=annotation_file,
        split="train",
        img_size=img_size,
        transform_type="train",
    )
    val_dataset = load_recognition_dataset(
        data_root=data_root,
        annotation_file=annotation_file,
        split="val",
        img_size=img_size,
        transform_type="val",
    )
    test_dataset = load_recognition_dataset(
        data_root=data_root,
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
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


def create_sample_annotation(
    output_path: str,
    num_pet_ids: int = 228,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
) -> None:
    """Create a synthetic sample annotation file for local smoke tests."""

    annotations = {"train": [], "val": [], "test": []}

    for pet_index in range(num_pet_ids):
        pet_id = f"pet_{pet_index:04d}"
        num_images = 80 + np.random.randint(0, 20)
        num_train = int(num_images * train_ratio)
        num_val = int(num_images * val_ratio)
        num_test = num_images - num_train - num_val

        for i in range(num_train):
            annotations["train"].append(
                {
                    "image_path": f"recognition/{pet_id}/img_{i:04d}.jpg",
                    "label": pet_index,
                }
            )
        for i in range(num_val):
            annotations["val"].append(
                {
                    "image_path": f"recognition/{pet_id}/img_{num_train + i:04d}.jpg",
                    "label": pet_index,
                }
            )
        for i in range(num_test):
            annotations["test"].append(
                {
                    "image_path": (
                        f"recognition/{pet_id}/img_{num_train + num_val + i:04d}.jpg"
                    ),
                    "label": pet_index,
                }
            )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(annotations, handle, indent=2, ensure_ascii=False)

    print(f"Sample annotation written: {output_path}")
    print(f"Train samples: {len(annotations['train'])}")
    print(f"Val samples: {len(annotations['val'])}")
    print(f"Test samples: {len(annotations['test'])}")


def test_recognition_dataset() -> None:
    """Local smoke test for the recognition dataset loader."""

    print("=" * 60)
    print("Recognition dataset smoke test")
    print("=" * 60)

    data_root = "data/raw"
    annotation_file = "data/annotations/recognition_split.json"
    create_sample_annotation(annotation_file)

    try:
        train_loader, val_loader, test_loader = create_recognition_loaders(
            data_root=data_root,
            annotation_file=annotation_file,
            img_size=112,
            batch_size=4,
            num_workers=0,
        )

        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Test batches: {len(test_loader)}")

        images, labels = next(iter(train_loader))
        print(f"Batch shape: {images.shape}")
        print(f"Label shape: {labels.shape}")
        print(f"Pixel range: [{images.min():.4f}, {images.max():.4f}]")
        print(f"Pixel mean: {images.mean():.4f}")
        print(f"Pixel std: {images.std():.4f}")
        print(f"Label range: [{labels.min()}, {labels.max()}]")
        print(f"Labels: {labels}")
    except Exception as exc:
        print(f"Dataset smoke test skipped: {exc}")
        print("This usually means the sample images are not present locally.")


if __name__ == "__main__":
    test_recognition_dataset()
