"""Train a Faster R-CNN cat-face detector on COCO-style annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

from configs.config import DETECTOR_CKPT, NUM_DETECTOR_CLASSES


class CocoDetectionDataset(Dataset):
    def __init__(self, image_dir: str | Path, annotation_path: str | Path) -> None:
        self.image_dir = Path(image_dir)
        data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
        self.images = {item["id"]: item for item in data["images"]}
        grouped: dict[int, list[dict[str, Any]]] = {}
        for ann in data["annotations"]:
            grouped.setdefault(int(ann["image_id"]), []).append(ann)
        self.items = []
        for image_id, image_info in self.images.items():
            self.items.append((image_id, image_info, grouped.get(int(image_id), [])))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        image_id, image_info, annotations = self.items[index]
        image = Image.open(self.image_dir / image_info["file_name"]).convert("RGB")
        tensor = TF.to_tensor(image)

        boxes = []
        labels = []
        areas = []
        for ann in annotations:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(int(ann.get("category_id", 1)))
            areas.append(float(w * h))

        boxes_tensor = (
            torch.tensor(boxes, dtype=torch.float32)
            if boxes
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        labels_tensor = (
            torch.tensor(labels, dtype=torch.int64)
            if labels
            else torch.zeros((0,), dtype=torch.int64)
        )
        areas_tensor = (
            torch.tensor(areas, dtype=torch.float32)
            if areas
            else torch.zeros((0,), dtype=torch.float32)
        )

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([image_id]),
            "area": areas_tensor,
            "iscrowd": torch.zeros((len(boxes_tensor),), dtype=torch.int64),
        }
        return tensor, target


def collate_fn(batch: list[tuple[torch.Tensor, dict[str, Any]]]) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    return [sample[0] for sample in batch], [sample[1] for sample in batch]


def build_model(num_classes: int = NUM_DETECTOR_CLASSES) -> torch.nn.Module:
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    for images, targets in loader:
        images = [image.to(device) for image in images]
        targets = [
            {key: value.to(device) for key, value in target.items()}
            for target in targets
        ]
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += float(loss.item())
    return running_loss / max(len(loader), 1)


@torch.no_grad()
def validate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    for images, targets in loader:
        images = [image.to(device) for image in images]
        targets = [
            {key: value.to(device) for key, value in target.items()}
            for target in targets
        ]
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        running_loss += float(loss.item())
    model.eval()
    return running_loss / max(len(loader), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train cat-face Faster R-CNN detector")
    parser.add_argument("--train_images", default="data/petface_detection/images/train")
    parser.add_argument("--val_images", default="data/petface_detection/images/val")
    parser.add_argument(
        "--train_annotations",
        default="data/petface_detection/annotations/train.json",
    )
    parser.add_argument(
        "--val_annotations",
        default="data/petface_detection/annotations/val.json",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--output", default=str(DETECTOR_CKPT))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)

    train_dataset = CocoDetectionDataset(args.train_images, args.train_annotations)
    val_dataset = CocoDetectionDataset(args.val_images, args.val_annotations)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1)
    )

    best_val_loss = float("inf")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate_loss(model, val_loader, device)
        scheduler.step()
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}"
        )
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        torch.save(checkpoint, output_path.parent / "latest.pth")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, output_path)
            print(f"Saved new best detector checkpoint to {output_path}")


if __name__ == "__main__":
    main()
