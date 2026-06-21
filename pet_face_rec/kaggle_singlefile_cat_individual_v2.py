"""
Standalone Kaggle single-file training script v2 for the cat-individuals dataset.

Paste the whole file into a single Kaggle notebook cell and run it.
This version does not require the repository to be mounted in Kaggle.

v2 changes over v1 (kaggle_singlefile_cat_individual_final.py):
  - Backbone: pretrained ResNet-18 (torchvision) replaces PetFaceNetCBAM
  - Image size: 112 -> 224 (Resize(256)->RandomCrop(224) for train)
  - ArcFace: margin=0.3, scale=30 (was 0.5, 64)
  - Stage B: 50 epochs (was 20), Stage C: 10 epochs (was 5)
  - No Stage A needed (pretrained backbone)
  - Warmup + cosine LR schedule (5-epoch linear warmup)
  - ImageNet normalization (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
  - FORCE_RESTART = True (old checkpoints incompatible with new architecture)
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
import torchvision.models as models
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# ============================================================
# User configuration
# ============================================================

CAT_DATASET_CANDIDATES = [
    Path("/kaggle/input/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset"),
]

CAT_DATASET_ROOT_OVERRIDE = None
IDENTITY_ROOT_OVERRIDE = None
BOOTSTRAP_PRETRAINED_CKPT = None

WORK_DIR = Path("/kaggle/working/petface_cat_individual_v2_run")
ZIP_PATH = Path("/kaggle/working/petface_cat_individual_v2_artifacts.zip")

IMG_SIZE = 224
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
STAGE_A_EPOCHS = 0
STAGE_B_EPOCHS = 50
STAGE_C_EPOCHS = 10
WARMUP_EPOCHS = 5
SEED = 42
MAX_GALLERY_IMAGES_PER_PET = 50
SKIP_GALLERY = False
AUTO_RESUME = True
FORCE_RESTART = True
RESUME_CHECKPOINT_OVERRIDE = None

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run(cmd: list[str]) -> None:
    print("\n[RUN]", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)


def print_gpu_info() -> None:
    print("=" * 80)
    print("GPU INFO")
    print("=" * 80)
    try:
        run(["nvidia-smi"])
    except Exception as exc:
        print("[WARN] nvidia-smi failed:", exc)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def model_state_dict(model: nn.Module) -> dict[str, Any]:
    return unwrap_model(model).state_dict()


def load_model_state(model: nn.Module, state_dict: dict[str, Any]) -> None:
    unwrap_model(model).load_state_dict(state_dict, strict=False)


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


def configure_training_hardware() -> tuple[torch.device, int, int, int]:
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

    effective_batch_size = resolve_effective_batch_size(gpu_count)
    num_workers = resolve_num_workers(gpu_count)
    return device, gpu_count, effective_batch_size, num_workers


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
        1
        for file in path.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES
    )


def resolve_cat_dataset_root() -> Path:
    if CAT_DATASET_ROOT_OVERRIDE is not None:
        override = Path(CAT_DATASET_ROOT_OVERRIDE)
        if override.exists():
            return override.resolve()

    for candidate in CAT_DATASET_CANDIDATES:
        if candidate.exists():
            return candidate.resolve()

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        discovered: list[Path] = []
        for path in kaggle_input.rglob("*"):
            if not path.is_dir():
                continue
            name = path.name.lower()
            if "cat-individual" in name or "cat_individual" in name:
                discovered.append(path)
        if discovered:
            discovered.sort(key=lambda item: (len(item.parts), str(item)))
            return discovered[0].resolve()

    raise FileNotFoundError(
        "Could not auto-discover the Kaggle cat-individuals dataset mount. "
        "Set CAT_DATASET_ROOT_OVERRIDE manually if needed."
    )


def discover_identity_root(dataset_root: Path, min_id_dirs: int = 20) -> Path:
    if IDENTITY_ROOT_OVERRIDE is not None:
        override = Path(IDENTITY_ROOT_OVERRIDE)
        if override.exists():
            return override.resolve()

    candidates: list[tuple[int, int, Path]] = []
    search_roots = [dataset_root]
    search_roots.extend(path for path in dataset_root.rglob("*") if path.is_dir())

    for path in search_roots:
        try:
            subdirs = [child for child in path.iterdir() if child.is_dir()]
        except OSError:
            continue
        if not subdirs:
            continue

        identity_dirs = 0
        image_count = 0
        for child in subdirs:
            num_images = count_images_in_dir(child)
            if num_images > 0:
                identity_dirs += 1
                image_count += num_images

        if identity_dirs >= min_id_dirs:
            candidates.append((identity_dirs, image_count, path))

    if not candidates:
        raise FileNotFoundError(
            "Could not auto-discover the identity root. "
            "Set IDENTITY_ROOT_OVERRIDE manually if needed."
        )

    candidates.sort(key=lambda item: (item[0], item[1], -len(item[2].parts)), reverse=True)
    return candidates[0][2].resolve()


def print_dataset_preview(dataset_root: Path, identity_root: Path) -> None:
    print("=" * 80)
    print("DATASET ROOT")
    print("=" * 80)
    print(dataset_root)
    print("\nTop-level items:")
    for item in sorted(dataset_root.iterdir())[:30]:
        print(item)

    print("=" * 80)
    print("IDENTITY ROOT")
    print("=" * 80)
    print(identity_root)
    print("\nSample identities:")
    for item in sorted([path for path in identity_root.iterdir() if path.is_dir()])[:10]:
        print(item.name, count_images_in_dir(item))


def prepare_work_dir(path: Path, force_restart: bool) -> None:
    if force_restart and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def normalize_tensor_embeddings(tensor: torch.Tensor) -> torch.Tensor:
    return F.normalize(tensor, p=2, dim=1)


def normalize_vector(vector: torch.Tensor) -> torch.Tensor:
    return F.normalize(vector.unsqueeze(0), p=2, dim=1).squeeze(0)


def collect_identity_folders(data_root: Path, min_images: int) -> list[tuple[str, list[Path]]]:
    identities: list[tuple[str, list[Path]]] = []
    for class_dir in sorted(path for path in data_root.iterdir() if path.is_dir()):
        images = sorted(
            image_path
            for image_path in class_dir.iterdir()
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(images) < min_images:
            continue
        identities.append((class_dir.name, images))
    return identities


def build_split_payload(
    data_root: Path,
    min_images: int,
    val_per_id: int,
    open_set_ratio: float,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    identities = collect_identity_folders(data_root, min_images=min_images)
    if not identities:
        raise RuntimeError("No usable identity folders were found.")

    identity_names = [name for name, _ in identities]
    rng.shuffle(identity_names)

    if len(identity_names) <= 2:
        open_set_count = 0
    else:
        proposed = max(1, int(len(identity_names) * open_set_ratio))
        open_set_count = min(len(identity_names) - 1, proposed)
    open_set_ids = set(identity_names[:open_set_count])

    closed_set = [(name, images) for name, images in identities if name not in open_set_ids]
    class_to_idx = {name: idx for idx, (name, _) in enumerate(sorted(closed_set))}

    train_entries: list[dict[str, Any]] = []
    val_entries: list[dict[str, Any]] = []
    open_set_entries: list[dict[str, Any]] = []

    for name, images in identities:
        rel_paths = [str(path.relative_to(data_root)).replace("\\", "/") for path in images]
        if name in open_set_ids:
            open_set_entries.extend(
                {"path": rel_path, "identity": name}
                for rel_path in rel_paths
            )
            continue

        rng.shuffle(rel_paths)
        effective_val_per_id = min(val_per_id, max(1, len(rel_paths) - 1))
        val_paths = rel_paths[:effective_val_per_id]
        train_paths = rel_paths[effective_val_per_id:]
        label = class_to_idx[name]

        train_entries.extend(
            {"path": rel_path, "label": label, "identity": name}
            for rel_path in train_paths
        )
        val_entries.extend(
            {"path": rel_path, "label": label, "identity": name}
            for rel_path in val_paths
        )

    if not train_entries or not val_entries:
        raise RuntimeError("The generated split is empty. Adjust MIN_IMAGES or VAL_PER_ID.")

    return {
        "num_classes": len(class_to_idx),
        "class_to_idx": class_to_idx,
        "train": train_entries,
        "val": val_entries,
        "open_set": open_set_entries,
        "meta": {
            "seed": seed,
            "min_images": min_images,
            "val_per_id": val_per_id,
            "open_set_ratio": open_set_ratio,
        },
    }


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(path)


def save_torch_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, temp_path)
    temp_path.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python_random_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    python_state = state.get("python_random_state")
    if python_state is not None:
        random.setstate(python_state)
    torch_state = state.get("torch_rng_state")
    if torch_state is not None:
        torch.set_rng_state(torch_state)
    cuda_state = state.get("cuda_rng_state_all")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


def serialize_stage_plan(stage_plan: list[tuple[str, int]]) -> list[dict[str, Any]]:
    return [{"stage": stage, "epochs": epochs} for stage, epochs in stage_plan]


def deserialize_stage_plan(payload: Any) -> list[tuple[str, int]]:
    if not isinstance(payload, list):
        return []
    deserialized: list[tuple[str, int]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        stage = item.get("stage")
        epochs = item.get("epochs")
        if isinstance(stage, str) and isinstance(epochs, int):
            deserialized.append((stage, epochs))
    return deserialized


def stage_index(stage_plan: list[tuple[str, int]], stage_name: str | None) -> int:
    if stage_name is None:
        return -1
    for index, (stage, _) in enumerate(stage_plan):
        if stage == stage_name:
            return index
    return -1


def checkpoint_best_state(checkpoint: dict[str, Any]) -> dict[str, Any]:
    best_state = checkpoint.get("best_state")
    if isinstance(best_state, dict):
        return {
            "best_acc": float(best_state.get("best_acc", -1.0)),
            "stage": best_state.get("stage"),
            "epoch": int(best_state.get("epoch", 0)),
        }
    return {
        "best_acc": float(checkpoint.get("best_acc", -1.0)),
        "stage": checkpoint.get("best_stage", checkpoint.get("stage")),
        "epoch": int(checkpoint.get("best_epoch", checkpoint.get("epoch", 0))),
    }


# Keep legacy classes for backward compatibility (not used in v2 but kept for checkpoint loading)
class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out)


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class ConvBNReLU(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PetFaceNetCBAM(nn.Module):
    """Legacy v1 model class kept for backward compatibility."""
    def __init__(self, embedding_dim: int = 512) -> None:
        super().__init__()

        self.layer1 = nn.Sequential(
            ConvBNReLU(3, 64),
            ConvBNReLU(64, 64),
            nn.MaxPool2d(2),
        )
        self.cbam1 = CBAM(64, reduction=8)

        self.layer2 = nn.Sequential(
            ConvBNReLU(64, 128),
            ConvBNReLU(128, 128),
            nn.MaxPool2d(2),
        )
        self.cbam2 = CBAM(128, reduction=16)

        self.layer3 = nn.Sequential(
            ConvBNReLU(128, 256),
            ConvBNReLU(256, 256),
            ConvBNReLU(256, 256),
            nn.MaxPool2d(2),
        )
        self.cbam3 = CBAM(256, reduction=16)

        self.layer4 = nn.Sequential(
            ConvBNReLU(256, 512),
            ConvBNReLU(512, 512),
            ConvBNReLU(512, 512),
            nn.MaxPool2d(2),
        )
        self.cbam4 = CBAM(512, reduction=16)

        self.layer5 = nn.Sequential(
            ConvBNReLU(512, 512),
            ConvBNReLU(512, 512),
            ConvBNReLU(512, 512),
            nn.MaxPool2d(2),
        )

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.embedding_head = nn.Sequential(
            nn.Identity(),
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cbam1(self.layer1(x))
        x = self.cbam2(self.layer2(x))
        x = self.cbam3(self.layer3(x))
        x = self.cbam4(self.layer4(x))
        x = self.layer5(x)
        x = self.avg_pool(x).flatten(1)
        x = self.embedding_head(x)
        return normalize_tensor_embeddings(x)


# ============================================================
# v2 Model: PetBodyNetResNet18
# ============================================================

class PetBodyNetResNet18(nn.Module):
    def __init__(self, embedding_dim: int = 512) -> None:
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Remove the final FC layer
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # output: (batch, 512, 1, 1)
        self.embedding_head = nn.Sequential(
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).flatten(1)   # (batch, 512)
        x = self.embedding_head(x)        # (batch, embedding_dim)
        return F.normalize(x, p=2, dim=1)


# ============================================================
# v2 warmup + cosine LR scheduler
# ============================================================

def warmup_cosine_scheduler(optimizer: torch.optim.Optimizer, warmup_epochs: int, total_epochs: int):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return 0.1 + 0.9 * epoch / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class ArcFace(nn.Module):
    def __init__(
        self,
        num_classes: int,
        feat_dim: int,
        scale: float = 30.0,
        margin: float = 0.3,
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
        for class_idx in range(self.num_classes):
            mask = labels == class_idx
            if mask.sum() == 0:
                continue
            mean_features = features[mask].mean(dim=0)
            self.centers[class_idx] = self.centers[class_idx] + self.alpha * (
                mean_features - self.centers[class_idx]
            )


# ============================================================
# v2 Transforms (ImageNet normalization, 224px)
# ============================================================

def train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(0.3, 0.3, 0.2, 0.05),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
        ]
    )


def val_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


@dataclass
class Sample:
    path: str
    label: int
    identity: str


class PetIdentityDataset(Dataset):
    def __init__(self, samples: list[Sample], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image = Image.open(sample.path).convert("RGB")
        return self.transform(image), sample.label


def load_split(data_root: Path, split_payload: dict[str, Any]) -> tuple[list[Sample], list[Sample], int]:
    train_samples = [
        Sample(
            path=str((data_root / item["path"]).resolve()),
            label=int(item["label"]),
            identity=str(item["identity"]),
        )
        for item in split_payload["train"]
    ]
    val_samples = [
        Sample(
            path=str((data_root / item["path"]).resolve()),
            label=int(item["label"]),
            identity=str(item["identity"]),
        )
        for item in split_payload["val"]
    ]
    num_classes = int(split_payload["num_classes"])
    return train_samples, val_samples, num_classes


def build_loaders(
    train_samples: list[Sample],
    val_samples: list[Sample],
    train_batch_size: int,
    val_batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    common_loader_kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        common_loader_kwargs["persistent_workers"] = True
        common_loader_kwargs["prefetch_factor"] = PREFETCH_FACTOR

    train_loader = DataLoader(
        PetIdentityDataset(train_samples, train_transform()),
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=len(train_samples) > train_batch_size,
        **common_loader_kwargs,
    )
    val_loader = DataLoader(
        PetIdentityDataset(val_samples, val_transform()),
        batch_size=val_batch_size,
        shuffle=False,
        drop_last=False,
        **common_loader_kwargs,
    )
    return train_loader, val_loader


def freeze_layers(model: nn.Module, stage: str) -> None:
    model = unwrap_model(model)
    if stage == "A":
        for name, parameter in model.named_parameters():
            parameter.requires_grad = "embedding_head" in name
    elif stage == "B":
        for parameter in model.parameters():
            parameter.requires_grad = True
    elif stage == "C":
        # For ResNet-18: freeze layer1 and layer2 (the first two residual blocks)
        # ResNet-18 Sequential children: 0=conv1, 1=bn1, 2=relu, 3=maxpool,
        #   4=layer1, 5=layer2, 6=layer3, 7=layer4, 8=avgpool
        for name, parameter in model.named_parameters():
            parameter.requires_grad = not (
                name.startswith("features.4.") or name.startswith("features.5.")
            )
    else:
        raise ValueError(f"Unknown stage: {stage}")


def stage_lr(stage: str) -> float:
    return {"A": 1e-3, "B": 5e-4, "C": 1e-5}[stage]


def evaluate(
    model: nn.Module,
    arcface: ArcFace,
    center_loss: CenterLoss,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    eval_model = unwrap_model(model)
    eval_model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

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


def load_pretrained_if_available(
    model: nn.Module,
    device: torch.device,
    checkpoint_path: str | None,
) -> bool:
    if not checkpoint_path:
        return False

    path = Path(checkpoint_path)
    if not path.exists():
        print(f"[INFO] Bootstrap warm-start checkpoint not found: {path}")
        return False

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "backbone" in checkpoint:
            state_dict = checkpoint["backbone"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=False)
    print(f"[INFO] Loaded bootstrap warm-start checkpoint from: {path}")
    return True


def resolve_split_payload(identity_root: Path) -> tuple[dict[str, Any], Path]:
    split_path = WORK_DIR / "split.json"
    if AUTO_RESUME and not FORCE_RESTART and split_path.exists():
        print(f"[INFO] Reusing existing split file for resume: {split_path}")
        return load_json(split_path), split_path

    split_payload = build_split_payload(
        data_root=identity_root,
        min_images=MIN_IMAGES,
        val_per_id=VAL_PER_ID,
        open_set_ratio=OPEN_SET_RATIO,
        seed=SEED,
    )
    save_json(split_path, split_payload)
    return split_payload, split_path


def load_checkpoint_state(path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    return checkpoint if isinstance(checkpoint, dict) else {"model": checkpoint}


def resolve_resume_candidates(checkpoint_dir: Path) -> list[Path]:
    raw_candidates: list[Path] = []
    if RESUME_CHECKPOINT_OVERRIDE:
        override = Path(RESUME_CHECKPOINT_OVERRIDE)
        if override.is_dir():
            raw_candidates.extend(
                [
                    override / "latest_model.pth",
                    override / "best_model.pth",
                    override / "checkpoints" / "latest_model.pth",
                    override / "checkpoints" / "best_model.pth",
                ]
            )
        else:
            raw_candidates.append(override)

    raw_candidates.extend(
        [
            checkpoint_dir / "latest_model.pth",
            checkpoint_dir / "best_model.pth",
        ]
    )

    deduped: list[Path] = []
    seen: set[str] = set()
    for candidate in raw_candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def load_resume_checkpoint(
    checkpoint_dir: Path,
    device: torch.device,
) -> tuple[Path | None, dict[str, Any] | None]:
    if FORCE_RESTART or not AUTO_RESUME:
        return None, None

    for candidate in resolve_resume_candidates(checkpoint_dir):
        if not candidate.exists():
            continue
        try:
            checkpoint = load_checkpoint_state(candidate, device)
        except Exception as exc:
            print(f"[WARN] Failed to load resume checkpoint {candidate}: {exc}")
            continue
        if "model" not in checkpoint:
            print(f"[WARN] Resume checkpoint missing model weights: {candidate}")
            continue
        print(f"[INFO] Auto-resume checkpoint loaded from: {candidate}")
        return candidate, checkpoint

    return None, None


def save_training_sidecars(
    checkpoint_dir: Path,
    history: list[dict[str, Any]],
    best_state: dict[str, Any],
    stage: str,
    epoch: int,
    stage_epochs: int,
    resumed_from: str | None,
) -> None:
    save_json(checkpoint_dir / "training_history.json", {"history": history})
    save_json(
        checkpoint_dir / "training_state.json",
        {
            "current_stage": stage,
            "current_epoch": epoch,
            "stage_epochs": stage_epochs,
            "best_state": best_state,
            "history_length": len(history),
            "resumed_from": resumed_from,
            "updated_at": int(time.time()),
        },
    )


def train_stage(
    stage: str,
    model: nn.Module,
    arcface: ArcFace,
    center_loss: CenterLoss,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    checkpoint_dir: Path,
    best_state: dict[str, Any],
    history: list[dict[str, Any]],
    amp_enabled: bool,
    stage_plan: list[tuple[str, int]],
    num_classes: int,
    resume_checkpoint: dict[str, Any] | None = None,
    resumed_from: str | None = None,
) -> dict[str, Any]:
    freeze_layers(model, stage)
    trainable_model_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    base_lr = stage_lr(stage)
    optimizer = torch.optim.AdamW(
        trainable_model_params + list(arcface.parameters()),
        lr=base_lr,
        weight_decay=5e-4,
    )

    # Use warmup + cosine LR schedule for Stage B and C
    total_epochs_for_schedule = WARMUP_EPOCHS + epochs
    scheduler = warmup_cosine_scheduler(optimizer, WARMUP_EPOCHS, total_epochs_for_schedule)

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 1

    if resume_checkpoint is not None:
        if "optimizer" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        if "scheduler" in resume_checkpoint:
            scheduler.load_state_dict(resume_checkpoint["scheduler"])
        if amp_enabled and resume_checkpoint.get("scaler") is not None:
            scaler.load_state_dict(resume_checkpoint["scaler"])
        restore_rng_state(resume_checkpoint.get("rng_state"))
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        print(f"[INFO] Resuming Stage {stage} from epoch {start_epoch}/{epochs}")

    if start_epoch > epochs:
        print(f"[INFO] Stage {stage} already completed at epoch {start_epoch - 1}; skipping.")
        return best_state

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                embeddings = model(images)
                loss_arc = arcface(embeddings, labels)
                loss_ctr = center_loss(embeddings, labels) * CENTER_LOSS_WEIGHT
                loss = loss_arc + loss_ctr

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                center_loss.update_centers(embeddings.detach(), labels)

            total_loss += float(loss.item())

        scheduler.step()
        train_loss = total_loss / max(len(train_loader), 1)
        val_loss, val_acc = evaluate(model, arcface, center_loss, val_loader, device)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_record = {
            "stage": stage,
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 4),
            "lr": round(current_lr, 8),
        }
        history.append(epoch_record)

        print(
            f"[Stage {stage}] epoch={epoch:03d}/{epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.2f} "
            f"lr={current_lr:.2e}"
        )

        if val_acc > float(best_state["best_acc"]):
            best_state["best_acc"] = val_acc
            best_state["stage"] = stage
            best_state["epoch"] = epoch
            best_checkpoint = {
                "format_version": 3,
                "model_version": "resnet18_v2",
                "stage": stage,
                "epoch": epoch,
                "stage_epochs": epochs,
                "stage_plan": serialize_stage_plan(stage_plan),
                "num_classes": num_classes,
                "best_acc": val_acc,
                "best_state": dict(best_state),
                "history": history,
                "model": model_state_dict(model),
                "arcface": arcface.state_dict(),
                "center_loss": center_loss.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if amp_enabled else None,
                "rng_state": capture_rng_state(),
            }
            save_torch_checkpoint(checkpoint_dir / "best_model.pth", best_checkpoint)

        latest_checkpoint = {
            "format_version": 3,
            "model_version": "resnet18_v2",
            "stage": stage,
            "epoch": epoch,
            "stage_epochs": epochs,
            "stage_plan": serialize_stage_plan(stage_plan),
            "num_classes": num_classes,
            "best_acc": best_state["best_acc"],
            "best_state": dict(best_state),
            "history": history,
            "model": model_state_dict(model),
            "arcface": arcface.state_dict(),
            "center_loss": center_loss.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if amp_enabled else None,
            "rng_state": capture_rng_state(),
        }
        save_torch_checkpoint(checkpoint_dir / "latest_model.pth", latest_checkpoint)
        save_training_sidecars(
            checkpoint_dir=checkpoint_dir,
            history=history,
            best_state=best_state,
            stage=stage,
            epoch=epoch,
            stage_epochs=epochs,
            resumed_from=resumed_from,
        )

    return best_state


@torch.no_grad()
def extract_embedding(
    model: nn.Module,
    image_path: Path,
    transform: transforms.Compose,
    device: torch.device,
) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    embedding = model(tensor).squeeze(0).cpu()
    return embedding


def build_gallery(
    model: nn.Module,
    identity_root: Path,
    gallery_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    model = unwrap_model(model)
    model.eval()
    transform = val_transform()
    records: list[dict[str, Any]] = []
    failed: list[str] = []

    for pet_dir in sorted(path for path in identity_root.iterdir() if path.is_dir()):
        image_paths = [
            image_path
            for image_path in sorted(pet_dir.iterdir())
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
        ][:MAX_GALLERY_IMAGES_PER_PET]
        if not image_paths:
            failed.append(pet_dir.name)
            continue

        embeddings: list[torch.Tensor] = []
        for image_path in image_paths:
            try:
                embeddings.append(extract_embedding(model, image_path, transform, device))
            except Exception:
                continue

        if not embeddings:
            failed.append(pet_dir.name)
            continue

        stacked = torch.stack(embeddings, dim=0)
        mean_embedding = normalize_vector(stacked.mean(dim=0)).tolist()
        records.append(
            {
                "pet_id": pet_dir.name,
                "embedding": [float(value) for value in mean_embedding],
                "species": "cat",
                "created_at": int(time.time()),
                "metadata": {"image_count": len(embeddings)},
            }
        )

    payload = {
        "backend": "json",
        "record_count": len(records),
        "records": records,
    }
    save_json(gallery_path, payload)
    return {"registered": len(records), "failed": failed, "gallery_count": len(records)}


def zip_outputs(run_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=run_dir)
    print(f"[INFO] Output zip created: {zip_path}")


def main() -> None:
    seed_everything(SEED)
    print_gpu_info()
    device, gpu_count, effective_batch_size, num_workers = configure_training_hardware()
    use_data_parallel = device.type == "cuda" and gpu_count > 1
    amp_enabled = resolve_amp_enabled(gpu_count, use_data_parallel)

    dataset_root = resolve_cat_dataset_root()
    identity_root = discover_identity_root(dataset_root)
    print_dataset_preview(dataset_root, identity_root)

    prepare_work_dir(WORK_DIR, FORCE_RESTART)
    checkpoint_dir = WORK_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    split_payload, split_path = resolve_split_payload(identity_root)
    print("=" * 80)
    print("SPLIT SUMMARY")
    print("=" * 80)
    print(
        json.dumps(
            {
                "num_classes": split_payload["num_classes"],
                "train_samples": len(split_payload["train"]),
                "val_samples": len(split_payload["val"]),
                "open_set_samples": len(split_payload["open_set"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    train_samples, val_samples, num_classes = load_split(identity_root, split_payload)
    train_batch_size = effective_batch_size
    val_batch_size = BATCH_SIZE
    resume_path, resume_checkpoint = load_resume_checkpoint(checkpoint_dir, device)
    train_loader, val_loader = build_loaders(
        train_samples,
        val_samples,
        train_batch_size,
        val_batch_size,
        num_workers,
    )

    print("=" * 80)
    print("TRAINING HARDWARE")
    print("=" * 80)
    print(
        json.dumps(
            {
                "device": str(device),
                "gpu_count": gpu_count,
                "batch_size_per_gpu_base": BATCH_SIZE,
                "train_batch_size": train_batch_size,
                "val_batch_size": val_batch_size,
                "num_workers": num_workers,
                "multi_gpu_mode": "DataParallel" if use_data_parallel else "single_gpu",
                "amp_enabled": amp_enabled,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    print("=" * 80)
    print("MODEL CONFIG (v2)")
    print("=" * 80)
    print(
        json.dumps(
            {
                "backbone": "ResNet-18 (pretrained, ImageNet)",
                "img_size": IMG_SIZE,
                "embedding_size": EMBEDDING_SIZE,
                "arc_margin": ARC_MARGIN,
                "arc_scale": ARC_SCALE,
                "center_loss_weight": CENTER_LOSS_WEIGHT,
                "warmup_epochs": WARMUP_EPOCHS,
                "stage_b_epochs": STAGE_B_EPOCHS,
                "stage_c_epochs": STAGE_C_EPOCHS,
                "normalization": "ImageNet",
                "force_restart": FORCE_RESTART,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    model = PetBodyNetResNet18(embedding_dim=EMBEDDING_SIZE).to(device)
    arcface = ArcFace(
        num_classes=num_classes,
        feat_dim=EMBEDDING_SIZE,
        scale=ARC_SCALE,
        margin=ARC_MARGIN,
    ).to(device)
    center_loss = CenterLoss(num_classes=num_classes, feat_dim=EMBEDDING_SIZE, alpha=0.5).to(device)

    if resume_checkpoint is not None:
        resume_num_classes = int(resume_checkpoint.get("num_classes", num_classes))
        if resume_num_classes != num_classes:
            raise RuntimeError(
                "Resume checkpoint num_classes does not match the current split. "
                f"checkpoint={resume_num_classes}, split={num_classes}"
            )
        load_model_state(model, resume_checkpoint["model"])
        if "arcface" in resume_checkpoint:
            arcface.load_state_dict(resume_checkpoint["arcface"])
        if "center_loss" in resume_checkpoint:
            center_loss.load_state_dict(resume_checkpoint["center_loss"])
        history = list(resume_checkpoint.get("history", []))
        best_state = checkpoint_best_state(resume_checkpoint)
        stage_plan = deserialize_stage_plan(resume_checkpoint.get("stage_plan"))
        if not stage_plan:
            stage_plan = [("B", STAGE_B_EPOCHS), ("C", STAGE_C_EPOCHS)]
        print(
            f"[INFO] Resume progress: stage={resume_checkpoint.get('stage')} "
            f"epoch={resume_checkpoint.get('epoch')} best_acc={best_state['best_acc']}"
        )
    else:
        loaded_pretrained = load_pretrained_if_available(model, device, BOOTSTRAP_PRETRAINED_CKPT)
        history = []
        best_state = {"best_acc": -1.0, "stage": None, "epoch": 0}
        # v2: No Stage A (pretrained backbone), start directly from Stage B
        stage_plan = [
            ("B", STAGE_B_EPOCHS),
            ("C", STAGE_C_EPOCHS),
        ]

    if use_data_parallel:
        model = nn.DataParallel(model, device_ids=list(range(gpu_count)))
        print(f"[INFO] Enabled DataParallel across {gpu_count} GPUs.")

    resume_stage_idx = stage_index(stage_plan, resume_checkpoint.get("stage") if resume_checkpoint else None)
    resume_epoch = int(resume_checkpoint.get("epoch", 0)) if resume_checkpoint else 0
    resumed_from = str(resume_path) if resume_path else None

    for stage, epochs in stage_plan:
        if epochs <= 0:
            continue
        current_stage_idx = stage_index(stage_plan, stage)
        stage_resume_checkpoint = None
        if resume_checkpoint is not None:
            if current_stage_idx < resume_stage_idx:
                print(f"[INFO] Skipping completed stage {stage} from resume checkpoint.")
                continue
            if current_stage_idx == resume_stage_idx:
                if resume_epoch >= epochs:
                    print(f"[INFO] Stage {stage} already finished in resume checkpoint.")
                    continue
                stage_resume_checkpoint = resume_checkpoint

        best_state = train_stage(
            stage=stage,
            model=model,
            arcface=arcface,
            center_loss=center_loss,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=epochs,
            checkpoint_dir=checkpoint_dir,
            best_state=best_state,
            history=history,
            amp_enabled=amp_enabled,
            stage_plan=stage_plan,
            num_classes=num_classes,
            resume_checkpoint=stage_resume_checkpoint,
            resumed_from=resumed_from,
        )

    history_path = WORK_DIR / "training_history.json"
    save_json(history_path, {"history": history})

    best_model_path = checkpoint_dir / "best_model.pth"
    latest_model_path = checkpoint_dir / "latest_model.pth"
    selected_ckpt = best_model_path if best_model_path.exists() else latest_model_path
    if selected_ckpt.exists():
        checkpoint = load_checkpoint_state(selected_ckpt, device)
        if "model" in checkpoint:
            load_model_state(model, checkpoint["model"])

    gallery_path = WORK_DIR / "gallery.json"
    gallery_summary = None
    if not SKIP_GALLERY:
        gallery_summary = build_gallery(model, identity_root, gallery_path, device)

    training_summary = {
        "model_version": "resnet18_v2",
        "backbone": "ResNet-18 (pretrained)",
        "img_size": IMG_SIZE,
        "embedding_size": EMBEDDING_SIZE,
        "arc_margin": ARC_MARGIN,
        "arc_scale": ARC_SCALE,
        "warmup_epochs": WARMUP_EPOCHS,
        "num_classes": num_classes,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "best_acc": None if best_state["best_acc"] < 0 else best_state["best_acc"],
        "best_stage": best_state["stage"],
        "best_epoch": best_state["epoch"],
        "stage_b_epochs": dict(stage_plan).get("B", 0),
        "stage_c_epochs": dict(stage_plan).get("C", 0),
    }
    training_summary_path = checkpoint_dir / "training_summary.json"
    save_json(training_summary_path, training_summary)

    run_summary = {
        "model_version": "resnet18_v2",
        "dataset_root": str(dataset_root),
        "identity_root": str(identity_root),
        "work_dir": str(WORK_DIR),
        "split_file": str(split_path),
        "checkpoint_dir": str(checkpoint_dir),
        "gallery_path": str(gallery_path) if gallery_path.exists() else None,
        "training_history_path": str(history_path),
        "gpu_count": gpu_count,
        "train_batch_size": train_batch_size,
        "val_batch_size": val_batch_size,
        "num_workers": num_workers,
        "amp_enabled": amp_enabled,
        "training_summary": training_summary,
        "gallery_summary": gallery_summary,
        "bootstrap_pretrained_ckpt": BOOTSTRAP_PRETRAINED_CKPT,
        "auto_resume": AUTO_RESUME,
        "force_restart": FORCE_RESTART,
        "resume_checkpoint": resumed_from,
    }
    summary_path = WORK_DIR / "kaggle_run_summary.json"
    save_json(summary_path, run_summary)

    zip_outputs(WORK_DIR, ZIP_PATH)

    print("=" * 80)
    print("IMPORTANT OUTPUTS")
    print("=" * 80)
    print("best_model.pth :", best_model_path)
    print("latest_model.pth:", latest_model_path)
    print("training_summary.json:", training_summary_path)
    print("training_history.json:", history_path)
    print("gallery.json:", gallery_path if gallery_path.exists() else "SKIPPED")
    print("run summary:", summary_path)
    print("zip package:", ZIP_PATH)
    print("=" * 80)
    print("RUN SUMMARY")
    print("=" * 80)
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
