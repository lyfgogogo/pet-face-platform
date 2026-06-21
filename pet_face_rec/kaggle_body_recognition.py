"""
Standalone Kaggle body recognition training script for cat-individuals dataset.

Pipeline:
  1. YOLOv8 body crop extraction from cat-individuals dataset
  2. ResNet-18 + ArcFace identity training on body crops
  3. Gallery export (JSON)

Paste the whole file into a single Kaggle notebook cell and run it.
Attach dataset: timost1234/cat-individuals
GPU: T4 x1 or x2
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18


# ============================================================
# User configuration
# ============================================================

CAT_DATASET_CANDIDATES = [
    Path("/kaggle/input/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset"),
]

WORK_DIR = Path("/kaggle/working/petface_body_recognition_run")
ZIP_PATH = Path("/kaggle/working/petface_body_recognition_artifacts.zip")

IMG_SIZE = 224  # ResNet standard
EMBEDDING_SIZE = 512
ARC_MARGIN = 0.3
ARC_SCALE = 30.0
CENTER_LOSS_WEIGHT = 0.001

BATCH_SIZE = 32
NUM_WORKERS = None
AUTO_SCALE_BATCH_FOR_MULTI_GPU = True
MAX_AUTO_BATCH_SIZE = 256
PREFETCH_FACTOR = 4
ENABLE_AMP = "auto"
MIN_IMAGES = 4
VAL_PER_ID = 2
OPEN_SET_RATIO = 0.15
STAGE_A_EPOCHS = 5   # Warmup with frozen backbone
STAGE_B_EPOCHS = 50  # Full finetune
STAGE_C_EPOCHS = 10  # Low-LR finetune
SEED = 42
MAX_GALLERY_IMAGES_PER_PET = 50
SKIP_GALLERY = False
AUTO_RESUME = True
FORCE_RESTART = False
RESUME_CHECKPOINT_OVERRIDE = None

# Body crop extraction
YOLO_CONF = 0.3
BODY_CROP_PADDING = 0.08
BODY_CROP_MIN_SIZE = 50
SKIP_EXTRACTION = False  # Set True if body crops already extracted

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ============================================================
# Install dependencies if needed
# ============================================================

def install_deps() -> None:
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        print("[INFO] Installing ultralytics...")
        import subprocess
        subprocess.run(["pip", "install", "-q", "ultralytics"], check=True)
        print("[INFO] ultralytics installed.")


install_deps()


# ============================================================
# Utilities
# ============================================================

def run_cmd(cmd: list[str]) -> None:
    print("\n[RUN]", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)


def print_gpu_info() -> None:
    print("=" * 80)
    print("GPU INFO")
    print("=" * 80)
    try:
        run_cmd(["nvidia-smi"])
    except Exception as exc:
        print("[WARN] nvidia-smi failed:", exc)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def normalize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return F.normalize(tensor, p=2, dim=1)


def normalize_vector(vector: torch.Tensor) -> torch.Tensor:
    return F.normalize(vector.unsqueeze(0), p=2, dim=1).squeeze(0)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_effective_batch_size(gpu_count: int) -> int:
    if gpu_count > 1 and AUTO_SCALE_BATCH_FOR_MULTI_GPU:
        return min(MAX_AUTO_BATCH_SIZE, BATCH_SIZE * gpu_count)
    return BATCH_SIZE


def resolve_num_workers(gpu_count: int) -> int:
    if NUM_WORKERS is not None:
        return NUM_WORKERS
    cpu_count = os.cpu_count() or 2
    if gpu_count <= 0:
        return min(2, cpu_count)
    return min(8, max(2, min(cpu_count, gpu_count * 4)))


def configure_hardware() -> tuple[torch.device, int, int, int]:
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        device = torch.device("cuda:0")
        torch.backends.cudnn.benchmark = gpu_count <= 1
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    else:
        gpu_count = 0
        device = torch.device("cpu")

    effective_batch = resolve_effective_batch_size(gpu_count)
    num_workers = resolve_num_workers(gpu_count)
    return device, gpu_count, effective_batch, num_workers


def resolve_amp_enabled(gpu_count: int, use_data_parallel: bool) -> bool:
    if ENABLE_AMP == "off":
        return False
    if ENABLE_AMP == "on":
        return torch.cuda.is_available()
    if not torch.cuda.is_available():
        return False
    if use_data_parallel:
        return False
    return True


def count_images_in_dir(path: Path) -> int:
    return sum(
        1 for f in path.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES
    )


# ============================================================
# Dataset discovery
# ============================================================

def resolve_cat_dataset_root() -> Path:
    for candidate in CAT_DATASET_CANDIDATES:
        if candidate.exists():
            return candidate.resolve()

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        discovered = []
        for path in kaggle_input.rglob("*"):
            if not path.is_dir():
                continue
            name = path.name.lower()
            if "cat-individual" in name or "cat_individual" in name:
                discovered.append(path)
        if discovered:
            discovered.sort(key=lambda p: (len(p.parts), str(p)))
            return discovered[0].resolve()

    raise FileNotFoundError(
        "Could not auto-discover cat-individuals dataset. "
        "Set CAT_DATASET_CANDIDATES manually."
    )


def discover_identity_root(dataset_root: Path, min_id_dirs: int = 20) -> Path:
    candidates = []
    search_roots = [dataset_root]
    search_roots.extend(p for p in dataset_root.rglob("*") if p.is_dir())

    for path in search_roots:
        try:
            subdirs = [c for c in path.iterdir() if c.is_dir()]
        except OSError:
            continue
        id_count = sum(1 for d in subdirs if count_images_in_dir(d) > 0)
        img_count = sum(count_images_in_dir(d) for d in subdirs)
        if id_count >= min_id_dirs:
            candidates.append((id_count, img_count, path))

    if not candidates:
        raise FileNotFoundError("Could not auto-discover identity root.")
    candidates.sort(key=lambda x: (x[0], x[1], -len(x[2].parts)), reverse=True)
    return candidates[0][2].resolve()


# ============================================================
# Phase 1: YOLOv8 body crop extraction
# ============================================================

def extract_body_crops(
    identity_root: Path,
    output_root: Path,
    yolo_conf: float = YOLO_CONF,
    padding: float = BODY_CROP_PADDING,
    min_size: int = BODY_CROP_MIN_SIZE,
) -> dict[str, Any]:
    """Extract body crops using YOLOv8."""
    from ultralytics import YOLO

    print("=" * 80)
    print("PHASE 1: BODY CROP EXTRACTION (YOLOv8)")
    print("=" * 80)

    output_root.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolov8n.pt")

    pet_dirs = sorted(p for p in identity_root.iterdir() if p.is_dir())
    print(f"Found {len(pet_dirs)} pet directories")

    stats = {"total": 0, "cropped": 0, "no_det": 0, "too_small": 0, "pets": 0}
    t0 = time.time()

    for idx, pet_dir in enumerate(pet_dirs, 1):
        out_dir = output_root / pet_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        cropped = 0

        for img_path in sorted(pet_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            stats["total"] += 1

            try:
                image = Image.open(img_path).convert("RGB")
                w, h = image.size
            except Exception:
                continue

            preds = model(image, verbose=False, conf=yolo_conf)
            best_box, best_conf = None, 0.0
            for box in preds[0].boxes:
                cls_id = int(box.cls[0])
                if cls_id not in (15, 16):
                    continue
                conf = float(box.conf[0])
                if conf > best_conf:
                    best_conf = conf
                    best_box = [int(v) for v in box.xyxy[0].tolist()]

            if best_box is None:
                stats["no_det"] += 1
                continue

            x1, y1, x2, y2 = best_box
            pad_x = int((x2 - x1) * padding)
            pad_y = int((y2 - y1) * padding)
            x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

            crop = image.crop((x1, y1, x2, y2))
            if crop.size[0] < min_size or crop.size[1] < min_size:
                stats["too_small"] += 1
                continue

            crop.save(out_dir / img_path.name)
            cropped += 1
            stats["cropped"] += 1

        if cropped > 0:
            stats["pets"] += 1

        if idx % 50 == 0 or idx == len(pet_dirs):
            elapsed = time.time() - t0
            print(f"  [{idx}/{len(pet_dirs)}] cropped={stats['cropped']} "
                  f"no_det={stats['no_det']} elapsed={elapsed:.1f}s")

    elapsed = time.time() - t0
    print(f"\nExtraction complete: {stats['cropped']}/{stats['total']} images, "
          f"{stats['pets']} pets, {elapsed:.1f}s")
    return stats


# ============================================================
# Model: ResNet-18 body feature extractor
# ============================================================

class PetBodyNetResNet18(nn.Module):
    """ResNet-18 based body feature extractor with ArcFace-ready embeddings."""

    def __init__(self, embedding_dim: int = 512) -> None:
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.embedding_head = nn.Sequential(
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).flatten(1)
        x = self.embedding_head(x)
        return normalize_tensor(x)


class ArcFace(nn.Module):
    def __init__(
        self, num_classes: int, feat_dim: int,
        scale: float = 64.0, margin: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes, feat_dim))
        nn.init.xavier_normal_(self.weight)
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        normalized_weight = F.normalize(self.weight, p=2, dim=1)
        cos_theta = F.linear(features, normalized_weight)
        sin_theta = torch.sqrt(torch.clamp(1.0 - cos_theta.pow(2), min=1e-7))
        cos_theta_m = cos_theta * self.cos_m - sin_theta * self.sin_m
        cos_theta_m = torch.where(cos_theta > self.th, cos_theta_m, cos_theta - self.mm)
        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        logits = one_hot * cos_theta_m + (1.0 - one_hot) * cos_theta
        logits = logits * self.scale
        return F.cross_entropy(logits, labels)


class CenterLoss(nn.Module):
    def __init__(self, num_classes: int, feat_dim: int, alpha: float = 0.5) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        centers_batch = self.centers[labels]
        return F.mse_loss(features, centers_batch)

    @torch.no_grad()
    def update_centers(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        for cls in range(self.num_classes):
            mask = labels == cls
            if mask.sum() == 0:
                continue
            self.centers[cls] = self.centers[cls] + self.alpha * (
                features[mask].mean(dim=0) - self.centers[cls]
            )


# ============================================================
# Data transforms (ImageNet normalization for ResNet-18)
# ============================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(0.3, 0.3, 0.2, 0.05),
        transforms.RandomRotation(15),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
    ])


def val_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ============================================================
# Dataset and split
# ============================================================

@dataclass
class Sample:
    path: str
    label: int
    identity: str


class PetBodyDataset(Dataset):
    def __init__(self, samples: list[Sample], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image = Image.open(sample.path).convert("RGB")
        return self.transform(image), sample.label


def collect_identity_folders(data_root: Path, min_images: int) -> list[tuple[str, list[Path]]]:
    identities = []
    for class_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        images = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(images) >= min_images:
            identities.append((class_dir.name, images))
    return identities


def build_split_payload(
    data_root: Path, min_images: int, val_per_id: int,
    open_set_ratio: float, seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    identities = collect_identity_folders(data_root, min_images=min_images)
    if not identities:
        raise RuntimeError("No usable identity folders found.")

    names = [n for n, _ in identities]
    rng.shuffle(names)

    open_count = max(1, int(len(names) * open_set_ratio)) if len(names) > 2 else 0
    open_count = min(len(names) - 1, open_count)
    open_ids = set(names[:open_count])

    closed = [(n, imgs) for n, imgs in identities if n not in open_ids]
    class_to_idx = {n: i for i, (n, _) in enumerate(sorted(closed))}

    train_items, val_items, open_items = [], [], []
    for name, images in identities:
        if name in open_ids:
            for img in images:
                open_items.append({"path": str(img), "label": -1, "identity": name})
            continue
        label = class_to_idx[name]
        shuffled = list(images)
        rng.shuffle(shuffled)
        for img in shuffled[:val_per_id]:
            val_items.append({"path": str(img), "label": label, "identity": name})
        for img in shuffled[val_per_id:]:
            train_items.append({"path": str(img), "label": label, "identity": name})

    return {
        "train": train_items,
        "val": val_items,
        "open_set": open_items,
        "num_classes": len(closed),
        "class_to_idx": class_to_idx,
        "seed": seed,
    }


def load_split(data_root: Path, payload: dict) -> tuple[list[Sample], list[Sample], int]:
    train = [Sample(path=str(Path(p["path"])), label=p["label"], identity=p["identity"])
             for p in payload["train"]]
    val = [Sample(path=str(Path(p["path"])), label=p["label"], identity=p["identity"])
           for p in payload["val"]]
    return train, val, int(payload["num_classes"])


# ============================================================
# Training
# ============================================================

def freeze_layers(model: nn.Module, stage: str) -> None:
    model = unwrap_model(model)
    if stage == "A":
        for name, param in model.named_parameters():
            param.requires_grad = "embedding_head" in name
    elif stage == "B":
        for param in model.parameters():
            param.requires_grad = True
    elif stage == "C":
        for name, param in model.named_parameters():
            param.requires_grad = not (
                name.startswith("features.0") or name.startswith("features.1")
                or name.startswith("features.2") or name.startswith("features.3")
            )


def stage_lr(stage: str) -> float:
    return {"A": 1e-3, "B": 5e-4, "C": 1e-5}[stage]


def evaluate(
    model: PetBodyNetResNet18, arcface: ArcFace, center_loss: CenterLoss,
    loader: DataLoader, device: torch.device,
) -> tuple[float, float]:
    eval_model = unwrap_model(model)
    eval_model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            embeddings = eval_model(images)
            arc_loss = arcface(embeddings, labels)
            ctr_loss = center_loss(embeddings, labels) * CENTER_LOSS_WEIGHT
            total_loss += float((arc_loss + ctr_loss).item())
            cosine = F.linear(embeddings, F.normalize(arcface.weight, p=2, dim=1))
            predictions = cosine.argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += int(labels.size(0))

    return total_loss / max(len(loader), 1), 100.0 * correct / max(total, 1)


def train_stage(
    stage: str, model: PetBodyNetResNet18, arcface: ArcFace,
    center_loss: CenterLoss, train_loader: DataLoader, val_loader: DataLoader,
    device: torch.device, epochs: int, checkpoint_dir: Path,
    best_state: dict, history: list, amp_enabled: bool,
    stage_plan: list, num_classes: int,
    resume_checkpoint: dict | None = None, resumed_from: str | None = None,
) -> dict:
    freeze_layers(model, stage)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable + list(arcface.parameters()),
        lr=stage_lr(stage), weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 1

    if resume_checkpoint is not None:
        if "optimizer" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        if "scheduler" in resume_checkpoint:
            scheduler.load_state_dict(resume_checkpoint["scheduler"])
        if "scaler" in resume_checkpoint and amp_enabled:
            scaler.load_state_dict(resume_checkpoint["scaler"])
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        print(f"[INFO] Resuming stage {stage} from epoch {start_epoch}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                embeddings = model(images)
                arc_loss = arcface(embeddings, labels)
                ctr_loss = center_loss(embeddings, labels) * CENTER_LOSS_WEIGHT
                loss = arc_loss + ctr_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            center_loss.update_centers(embeddings.detach(), labels)
            epoch_loss += float(loss.item())

        scheduler.step()
        val_loss, val_acc = evaluate(model, arcface, center_loss, val_loader, device)
        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        entry = {
            "stage": stage, "epoch": epoch,
            "train_loss": round(epoch_loss / max(len(train_loader), 1), 6),
            "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
            "lr": lr,
        }
        history.append(entry)
        print(f"  Stage {stage} Epoch {epoch}/{epochs} "
              f"train_loss={entry['train_loss']:.4f} val_loss={val_loss:.4f} "
              f"val_acc={val_acc:.2f}% lr={lr:.2e} [{elapsed:.1f}s]")

        if val_acc > best_state["best_acc"]:
            best_state.update({"best_acc": val_acc, "stage": stage, "epoch": epoch})
            ckpt = {
                "model": unwrap_model(model).state_dict(),
                "arcface": arcface.state_dict(),
                "center_loss": center_loss.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if amp_enabled else None,
                "num_classes": num_classes,
                "model_version": "resnet18_body_v1",
                "stage": stage, "epoch": epoch,
                "history": history, "best_state": best_state,
                "stage_plan": stage_plan,
            }
            torch.save(ckpt, checkpoint_dir / "best_model.pth")

        torch.save({
            "model": unwrap_model(model).state_dict(),
            "arcface": arcface.state_dict(),
            "center_loss": center_loss.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if amp_enabled else None,
            "num_classes": num_classes,
            "model_version": "resnet18_body_v1",
            "stage": stage, "epoch": epoch,
            "history": history, "best_state": best_state,
            "stage_plan": stage_plan,
        }, checkpoint_dir / "latest_model.pth")

    return best_state


# ============================================================
# Gallery building
# ============================================================

@torch.no_grad()
def extract_embedding(
    model: PetBodyNetResNet18, image_path: Path,
    transform: transforms.Compose, device: torch.device,
) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    return model(tensor).squeeze(0).cpu()


def build_gallery(
    model: PetBodyNetResNet18, identity_root: Path,
    gallery_path: Path, device: torch.device,
) -> dict:
    model = unwrap_model(model)
    model.eval()
    tfm = val_transform()
    records, failed = [], []

    for pet_dir in sorted(p for p in identity_root.iterdir() if p.is_dir()):
        imgs = sorted(
            p for p in pet_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )[:MAX_GALLERY_IMAGES_PER_PET]
        if not imgs:
            failed.append(pet_dir.name)
            continue

        embeddings = []
        for img_path in imgs:
            try:
                embeddings.append(extract_embedding(model, img_path, tfm, device))
            except Exception:
                continue

        if not embeddings:
            failed.append(pet_dir.name)
            continue

        stacked = torch.stack(embeddings, dim=0)
        mean_emb = normalize_vector(stacked.mean(dim=0)).tolist()
        records.append({
            "pet_id": pet_dir.name,
            "embedding": [float(v) for v in mean_emb],
            "species": "cat",
            "created_at": int(time.time()),
            "metadata": {"image_count": len(embeddings), "modality": "body"},
        })

    payload = {"backend": "json", "record_count": len(records), "records": records}
    save_json(gallery_path, payload)
    return {"registered": len(records), "failed": failed, "gallery_count": len(records)}


# ============================================================
# Resume helpers
# ============================================================

def load_checkpoint_state(path: Path, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt if isinstance(ckpt, dict) else {"model": ckpt}


def resolve_resume(checkpoint_dir: Path, device: torch.device) -> tuple:
    if FORCE_RESTART or not AUTO_RESUME:
        return None, None
    candidates = [
        checkpoint_dir / "latest_model.pth",
        checkpoint_dir / "best_model.pth",
    ]
    if RESUME_CHECKPOINT_OVERRIDE:
        override = Path(RESUME_CHECKPOINT_OVERRIDE)
        candidates.insert(0, override if override.is_file() else override / "best_model.pth")

    for path in candidates:
        if not path.exists():
            continue
        try:
            ckpt = load_checkpoint_state(path, device)
            if "model" in ckpt:
                print(f"[INFO] Resume checkpoint loaded: {path}")
                return path, ckpt
        except Exception as exc:
            print(f"[WARN] Failed to load {path}: {exc}")
    return None, None


def stage_index(plan: list, name: str | None) -> int:
    if name is None:
        return -1
    for i, (s, _) in enumerate(plan):
        if s == name:
            return i
    return -1


# ============================================================
# Main
# ============================================================

def main() -> None:
    seed_everything(SEED)
    print_gpu_info()
    device, gpu_count, effective_batch, num_workers = configure_hardware()
    use_dp = device.type == "cuda" and gpu_count > 1
    amp_enabled = resolve_amp_enabled(gpu_count, use_dp)

    # ── Phase 1: Extract body crops ──
    dataset_root = resolve_cat_dataset_root()
    identity_root = discover_identity_root(dataset_root)

    body_crops_root = WORK_DIR / "body_crops"
    if not SKIP_EXTRACTION:
        extraction_stats = extract_body_crops(identity_root, body_crops_root)
        save_json(WORK_DIR / "extraction_stats.json", extraction_stats)
        data_root = body_crops_root
    else:
        print("[INFO] Skipping extraction, using existing body crops")
        data_root = body_crops_root
        if not data_root.exists():
            raise FileNotFoundError(f"Body crops not found: {data_root}")

    # ── Phase 2: Training ──
    print("=" * 80)
    print("PHASE 2: BODY RECOGNITION TRAINING")
    print("=" * 80)

    prepare_work_dir = lambda p, force: (shutil.rmtree(p) if force and p.exists() else None,
                                          p.mkdir(parents=True, exist_ok=True))
    prepare_work_dir(WORK_DIR, FORCE_RESTART and SKIP_EXTRACTION)
    checkpoint_dir = WORK_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Build or load split
    split_path = WORK_DIR / "split.json"
    if AUTO_RESUME and not FORCE_RESTART and split_path.exists() and SKIP_EXTRACTION:
        print(f"[INFO] Reusing existing split: {split_path}")
        split_payload = load_json(split_path)
    else:
        split_payload = build_split_payload(
            data_root, MIN_IMAGES, VAL_PER_ID, OPEN_SET_RATIO, SEED,
        )
        save_json(split_path, split_payload)

    print(f"Split: {split_payload['num_classes']} classes, "
          f"{len(split_payload['train'])} train, {len(split_payload['val'])} val")

    train_samples, val_samples, num_classes = load_split(data_root, split_payload)
    train_batch = effective_batch
    val_batch = BATCH_SIZE

    # Build loaders
    loader_kw = {"num_workers": num_workers, "pin_memory": torch.cuda.is_available()}
    if num_workers > 0:
        loader_kw.update({"persistent_workers": True, "prefetch_factor": PREFETCH_FACTOR})

    train_loader = DataLoader(
        PetBodyDataset(train_samples, train_transform()),
        batch_size=train_batch, shuffle=True,
        drop_last=len(train_samples) > train_batch, **loader_kw,
    )
    val_loader = DataLoader(
        PetBodyDataset(val_samples, val_transform()),
        batch_size=val_batch, shuffle=False, drop_last=False, **loader_kw,
    )

    # Model
    model = PetBodyNetResNet18(embedding_dim=EMBEDDING_SIZE).to(device)
    arcface = ArcFace(num_classes=num_classes, feat_dim=EMBEDDING_SIZE,
                      scale=ARC_SCALE, margin=ARC_MARGIN).to(device)
    center_loss = CenterLoss(num_classes=num_classes, feat_dim=EMBEDDING_SIZE).to(device)

    # Resume
    resume_path, resume_ckpt = resolve_resume(checkpoint_dir, device)
    if resume_ckpt is not None:
        unwrap_model(model).load_state_dict(resume_ckpt["model"], strict=False)
        if "arcface" in resume_ckpt:
            arcface.load_state_dict(resume_ckpt["arcface"])
        if "center_loss" in resume_ckpt:
            center_loss.load_state_dict(resume_ckpt["center_loss"])
        history = list(resume_ckpt.get("history", []))
        best_state = resume_ckpt.get("best_state", {"best_acc": -1.0, "stage": None, "epoch": 0})
        stage_plan = resume_ckpt.get("stage_plan",
                                      [("A", STAGE_A_EPOCHS), ("B", STAGE_B_EPOCHS), ("C", STAGE_C_EPOCHS)])
    else:
        history = []
        best_state = {"best_acc": -1.0, "stage": None, "epoch": 0}
        stage_plan = [("A", STAGE_A_EPOCHS), ("B", STAGE_B_EPOCHS), ("C", STAGE_C_EPOCHS)]

    if use_dp:
        model = nn.DataParallel(model, device_ids=list(range(gpu_count)))
        print(f"[INFO] DataParallel across {gpu_count} GPUs")

    # Train stages
    resume_stage_idx = stage_index(stage_plan, resume_ckpt.get("stage") if resume_ckpt else None)
    resume_epoch = int(resume_ckpt.get("epoch", 0)) if resume_ckpt else 0
    resumed_from = str(resume_path) if resume_path else None

    for stage, epochs in stage_plan:
        if epochs <= 0:
            continue
        cur_idx = stage_index(stage_plan, stage)
        if resume_ckpt is not None:
            if cur_idx < resume_stage_idx:
                print(f"[INFO] Skipping completed stage {stage}")
                continue
            if cur_idx == resume_stage_idx and resume_epoch >= epochs:
                print(f"[INFO] Stage {stage} already finished")
                continue

        stage_resume = resume_ckpt if (cur_idx == resume_stage_idx) else None
        best_state = train_stage(
            stage=stage, model=model, arcface=arcface, center_loss=center_loss,
            train_loader=train_loader, val_loader=val_loader, device=device,
            epochs=epochs, checkpoint_dir=checkpoint_dir, best_state=best_state,
            history=history, amp_enabled=amp_enabled, stage_plan=stage_plan,
            num_classes=num_classes, resume_checkpoint=stage_resume,
            resumed_from=resumed_from,
        )

    # ── Export ──
    save_json(WORK_DIR / "training_history.json", {"history": history})

    best_path = checkpoint_dir / "best_model.pth"
    latest_path = checkpoint_dir / "latest_model.pth"
    selected = best_path if best_path.exists() else latest_path
    if selected.exists():
        ckpt = load_checkpoint_state(selected, device)
        if "model" in ckpt:
            unwrap_model(model).load_state_dict(ckpt["model"], strict=False)

    gallery_path = WORK_DIR / "gallery.json"
    gallery_summary = None
    if not SKIP_GALLERY:
        gallery_summary = build_gallery(model, body_crops_root, gallery_path, device)

    summary = {
        "model_version": "resnet18_body_v1",
        "backbone": "ResNet-18 (pretrained)",
        "img_size": IMG_SIZE,
        "embedding_size": EMBEDDING_SIZE,
        "arc_margin": ARC_MARGIN,
        "arc_scale": ARC_SCALE,
        "num_classes": num_classes,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "best_acc": best_state["best_acc"] if best_state["best_acc"] >= 0 else None,
        "best_stage": best_state["stage"],
        "best_epoch": best_state["epoch"],
        "stage_a_epochs": dict(stage_plan).get("A", 0),
        "stage_b_epochs": dict(stage_plan).get("B", 0),
        "stage_c_epochs": dict(stage_plan).get("C", 0),
    }
    save_json(checkpoint_dir / "training_summary.json", summary)

    run_summary = {
        "model_version": "resnet18_body_v1",
        "dataset_root": str(dataset_root),
        "identity_root": str(identity_root),
        "body_crops_root": str(body_crops_root),
        "work_dir": str(WORK_DIR),
        "gallery_path": str(gallery_path) if gallery_path.exists() else None,
        "gpu_count": gpu_count,
        "train_batch_size": train_batch,
        "val_batch_size": val_batch,
        "training_summary": summary,
        "gallery_summary": gallery_summary,
    }
    save_json(WORK_DIR / "kaggle_run_summary.json", run_summary)

    # Zip
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    shutil.make_archive(str(ZIP_PATH.with_suffix("")), "zip", root_dir=WORK_DIR)

    print("=" * 80)
    print("IMPORTANT OUTPUTS")
    print("=" * 80)
    print(f"best_model.pth:  {best_path}")
    print(f"latest_model.pth: {latest_path}")
    print(f"gallery.json:     {gallery_path}")
    print(f"zip package:      {ZIP_PATH}")
    print("=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
