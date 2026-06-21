"""
PetFaceNet 猫咪身份识别 - 优化版训练脚本 v2

主要改进：
1. 图片尺寸 112→224（细粒度识别）
2. Label Smoothing（防止过拟合）
3. AMP 混合精度（加速+稳定）
4. 学习率预热（CosineAnnealingWarmRestarts）
5. CutMix/MixUp 数据增强
6. 梯度裁剪（防止爆炸）
7. 断点续训（防中断）
8. 更强的 backbone（更深网络）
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
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# ============================================================
# 用户配置（调整这些参数来优化训练）
# ============================================================

# ---- 路径配置 ----
CAT_DATASET_CANDIDATES = [
    Path("/kaggle/input/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset"),
]
CAT_DATASET_ROOT_OVERRIDE = None
WORK_DIR = Path("/kaggle/working/petface_cat_individual_v2")
ZIP_PATH = Path("/kaggle/working/petface_v2_artifacts.zip")

# ---- 模型配置 ----
IMG_SIZE = 224              # 关键：224比112有更多细节
EMBEDDING_SIZE = 512
NUM_CLASSES_FALLBACK = 500  # 如果无法自动检测类别数

# ---- ArcFace 配置 ----
ARC_MARGIN = 0.5            # 角度间隔
ARC_SCALE = 64.0            # 缩放因子

# ---- CenterLoss 配置 ----
CENTER_LOSS_WEIGHT = 0.005  # 中心损失权重（稍微增加）

# ---- 训练策略配置 ----
BATCH_SIZE = 48             # 适度增加batch size
NUM_WORKERS = 4
STAGE_A_EPOCHS = 10         # 关键：启用预热阶段
STAGE_B_EPOCHS = 80         # 关键：增加训练轮数
STAGE_C_EPOCHS = 30         # 关键：精调阶段

# ---- 优化器配置 ----
BASE_LR = 1e-3
WEIGHT_DECAY = 5e-4
WARMUP_EPOCHS = 5           # 学习率预热

# ---- 数据增强配置 ----
USE_CUTMIX = True           # CutMix 增强
USE_MIXUP = True            # MixUp 增强
CUTMIX_PROB = 0.5           # CutMix 概率
MIXUP_PROB = 0.3            # MixUp 概率
MIXUP_ALPHA = 0.4           # MixUp alpha

# ---- 其他配置 ----
SEED = 42
MIN_IMAGES = 3             # 每类最少图片数
VAL_PER_ID = 2              # 每类验证图片数
OPEN_SET_RATIO = 0.1       # 开放集比例
LABEL_SMOOTHING = 0.1       # 标签平滑
GRAD_CLIP = 5.0             # 梯度裁剪阈值
MAX_GALLERY_IMAGES_PER_PET = 30
SKIP_GALLERY = False
AMP_MODE = "auto"            # "auto", "on", "off"
CHECKPOINT_RESUME = None    # 断点续训：None 或 checkpoint 路径

# ---- 断点续训配置 ----
RESUME_FROM_CHECKPOINT = "auto"  # "auto", True, False, 或具体路径
SAVE_RESUME_CKPT_EVERY = 5       # 每N个epoch保存一次断点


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
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)) else model


def model_state_dict(model: nn.Module) -> dict[str, Any]:
    return unwrap_model(model).state_dict()


def load_model_state(model: nn.Module, state_dict: dict[str, Any]) -> None:
    unwrap_model(model).load_state_dict(state_dict, strict=False)


def configure_hardware() -> tuple[torch.device, int, int, int]:
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        device = torch.device("cuda:0")
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    else:
        gpu_count = 0
        device = torch.device("cpu")

    cpu_count = os.cpu_count() or 4
    num_workers = min(8, max(4, cpu_count // 2))
    return device, gpu_count, BATCH_SIZE, num_workers


def resolve_amp_enabled() -> bool:
    if AMP_MODE == "off":
        return False
    if AMP_MODE == "on":
        return torch.cuda.is_available()
    if not torch.cuda.is_available():
        return False
    return True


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
            num_images = sum(
                1 for file in child.iterdir()
                if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES
            )
            if num_images > 0:
                identity_dirs += 1
                image_count += num_images

        if identity_dirs >= min_id_dirs:
            candidates.append((identity_dirs, image_count, path))

    if not candidates:
        raise FileNotFoundError(
            "Could not auto-discover the identity root."
        )

    candidates.sort(key=lambda item: (item[0], item[1], -len(item[2].parts)), reverse=True)
    return candidates[0][2].resolve()


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# ============================================================
# 模型定义（优化的 PetFaceNet）
# ============================================================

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


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.downsample = nn.Identity() if stride == 1 and in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.downsample(x)


class PetFaceNetV2(nn.Module):
    """优化的 PetFaceNet - 更深的网络 + CBAM"""

    def __init__(self, embedding_dim: int = 512, drop_rate: float = 0.3) -> None:
        super().__init__()

        # 更深的初始层
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.cbam0 = CBAM(64, reduction=8)

        # Stage 1: 64 -> 128
        self.layer1 = nn.Sequential(
            ConvBlock(64, 128, stride=2),
            ConvBlock(128, 128),
        )
        self.cbam1 = CBAM(128, reduction=8)
        self.pool1 = nn.MaxPool2d(2)

        # Stage 2: 128 -> 256
        self.layer2 = nn.Sequential(
            ConvBlock(128, 256, stride=2),
            ConvBlock(256, 256),
            ConvBlock(256, 256),
        )
        self.cbam2 = CBAM(256, reduction=16)

        # Stage 3: 256 -> 512
        self.layer3 = nn.Sequential(
            ConvBlock(256, 512, stride=2),
            ConvBlock(512, 512),
            ConvBlock(512, 512),
        )
        self.cbam3 = CBAM(512, reduction=16)

        # Stage 4: 512 -> 512
        self.layer4 = nn.Sequential(
            ConvBlock(512, 512, stride=2),
            ConvBlock(512, 512),
            ConvBlock(512, 512),
        )

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Embedding Head with Dropout
        self.embedding_head = nn.Sequential(
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.Dropout(drop_rate),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.cbam0(x)

        x = self.layer1(x)
        x = self.pool1(self.cbam1(x))

        x = self.layer2(x)
        x = self.pool1(self.cbam2(x))

        x = self.layer3(x)
        x = self.pool1(self.cbam3(x))

        x = self.layer4(x)
        x = self.avg_pool(x).flatten(1)
        x = self.embedding_head(x)

        # L2 normalize
        return F.normalize(x, p=2, dim=1)


# ============================================================
# ArcFace with Label Smoothing
# ============================================================

class ArcFaceWithSmoothing(nn.Module):
    def __init__(
        self,
        num_classes: int,
        feat_dim: int,
        scale: float = 64.0,
        margin: float = 0.5,
        label_smoothing: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin
        self.label_smoothing = label_smoothing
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

        # ArcFace margin
        cos_theta_m = cos_theta * self.cos_m - sin_theta * self.sin_m
        cos_theta_m = torch.where(cos_theta > self.th, cos_theta_m, cos_theta - self.mm)

        # One-hot with label smoothing
        if self.label_smoothing > 0:
            one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
            smooth_labels = one_hot * (1 - self.label_smoothing) + self.label_smoothing / self.num_classes
        else:
            smooth_labels = F.one_hot(labels, num_classes=self.num_classes).float()

        logits = smooth_labels * cos_theta_m + (1 - smooth_labels) * cos_theta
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
# 数据增强：CutMix & MixUp
# ============================================================

def rand_bbox(size: tuple[int, int], lam: float) -> tuple[int, int, int, int]:
    W = size[2]
    H = size[3]
    cut_rat = math.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = random.randint(0, W)
    cy = random.randint(0, H)
    bbx1 = max(0, cx - cut_w // 2)
    bby1 = max(0, cy - cut_h // 2)
    bbx2 = min(W, cx + cut_w // 2)
    bby2 = min(H, cy + cut_h // 2)
    return bbx1, bby1, bbx2, bby2


def cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, float]:
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    y_a, y_b = y, y[index]
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    return x, y_a, y_b, lam


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    lam = random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


# ============================================================
# 数据加载
# ============================================================

def train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomRotation(20),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # ImageNet norm
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
    ])


def val_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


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


def collect_identity_folders(data_root: Path, min_images: int) -> list[tuple[str, list[Path]]]:
    identities: list[tuple[str, list[Path]]] = []
    for class_dir in sorted(path for path in data_root.iterdir() if path.is_dir()):
        images = sorted(
            image_path
            for image_path in class_dir.iterdir()
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(images) >= min_images:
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

    open_set_count = max(1, int(len(identity_names) * open_set_ratio)) if len(identity_names) > 2 else 0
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
        effective_val = min(val_per_id, max(1, len(rel_paths) - 1))
        val_paths = rel_paths[:effective_val]
        train_paths = rel_paths[effective_val:]
        label = class_to_idx[name]

        train_entries.extend({"path": rel_path, "label": label, "identity": name} for rel_path in train_paths)
        val_entries.extend({"path": rel_path, "label": label, "identity": name} for rel_path in val_paths)

    return {
        "num_classes": len(class_to_idx),
        "class_to_idx": class_to_idx,
        "train": train_entries,
        "val": val_entries,
        "open_set": open_set_entries,
        "meta": {"seed": seed, "min_images": min_images, "val_per_id": val_per_id, "open_set_ratio": open_set_ratio},
    }


def load_split(data_root: Path, split_payload: dict[str, Any]) -> tuple[list[Sample], list[Sample], int]:
    train_samples = [
        Sample(path=str((data_root / item["path"]).resolve()), label=int(item["label"]), identity=str(item["identity"]))
        for item in split_payload["train"]
    ]
    val_samples = [
        Sample(path=str((data_root / item["path"]).resolve()), label=int(item["label"]), identity=str(item["identity"]))
        for item in split_payload["val"]
    ]
    num_classes = int(split_payload["num_classes"])
    return train_samples, val_samples, num_classes


def build_loaders(
    train_samples: list[Sample],
    val_samples: list[Sample],
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
        "prefetch_factor": 4 if num_workers > 0 else None,
    }
    if loader_kwargs["prefetch_factor"] is None:
        del loader_kwargs["prefetch_factor"]

    train_loader = DataLoader(
        PetIdentityDataset(train_samples, train_transform()),
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        PetIdentityDataset(val_samples, val_transform()),
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, val_loader


# ============================================================
# 学习率调度
# ============================================================

class WarmupCosineScheduler:
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_epochs: int, total_epochs: int, base_lr: float, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_epoch = 0

    def step(self) -> None:
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            lr = self.base_lr * self.current_epoch / self.warmup_epochs
        else:
            progress = (self.current_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


# ============================================================
# 训练逻辑
# ============================================================

def freeze_layers(model: PetFaceNetV2, stage: str) -> None:
    model = unwrap_model(model)
    if stage == "A":
        # 只训练 embedding head
        for name, param in model.named_parameters():
            param.requires_grad = "embedding_head" in name
    elif stage == "B":
        # 解冻部分 backbone
        for name, param in model.named_parameters():
            if "layer4" in name or "layer3" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
    elif stage == "C":
        # 全解冻
        for param in model.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unknown stage: {stage}")


def stage_lr(stage: str) -> float:
    return {"A": 5e-4, "B": 1e-3, "C": 5e-5}[stage]


def evaluate(
    model: PetFaceNetV2,
    arcface: ArcFaceWithSmoothing,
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


def train_stage(
    stage: str,
    model: PetFaceNetV2,
    arcface: ArcFaceWithSmoothing,
    center_loss: CenterLoss,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    checkpoint_dir: Path,
    best_state: dict[str, Any],
    history: list[dict[str, Any]],
    amp_enabled: bool,
    start_epoch: int = 1,
) -> dict[str, Any]:
    freeze_layers(model, stage)

    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    optimizer = torch.optim.AdamW(
        trainable_params + list(arcface.parameters()),
        lr=stage_lr(stage),
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=min(WARMUP_EPOCHS, epochs // 4),
        total_epochs=epochs,
        base_lr=stage_lr(stage),
    )

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # 数据增强
            use_cutmix = USE_CUTMIX and random.random() < CUTMIX_PROB
            use_mixup = USE_MIXUP and not use_cutmix and random.random() < MIXUP_PROB

            if use_cutmix:
                images, labels_a, labels_b, lam = cutmix_data(images, labels, alpha=1.0)
            elif use_mixup:
                images, labels_a, labels_b, lam = mixup_data(images, labels, alpha=MIXUP_ALPHA)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", enabled=amp_enabled):
                embeddings = model(images)

                if use_cutmix or use_mixup:
                    loss_arc = lam * arcface(embeddings, labels_a) + (1 - lam) * arcface(embeddings, labels_b)
                else:
                    loss_arc = arcface(embeddings, labels)

                loss_ctr = center_loss(embeddings, labels) * CENTER_LOSS_WEIGHT
                loss = loss_arc + loss_ctr

            scaler.scale(loss).backward()

            # 梯度裁剪
            if GRAD_CLIP > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

            scaler.step(optimizer)
            scaler.update()

            # 更新 Center
            with torch.no_grad():
                center_loss.update_centers(embeddings.detach(), labels)

            total_loss += float(loss.item()) * images.size(0)
            total_samples += images.size(0)

        scheduler.step()
        train_loss = total_loss / max(total_samples, 1)
        val_loss, val_acc = evaluate(model, arcface, center_loss, val_loader, device)
        current_lr = scheduler.get_lr()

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
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.2f}% lr={current_lr:.6f}"
        )

        # 保存最佳模型
        if val_acc > float(best_state.get("best_acc", -1)):
            best_state["best_acc"] = val_acc
            best_state["stage"] = stage
            best_state["epoch"] = epoch
            torch.save(
                {
                    "stage": stage,
                    "epoch": epoch,
                    "best_acc": val_acc,
                    "model": model_state_dict(model),
                    "arcface": arcface.state_dict(),
                    "center_loss": center_loss.state_dict(),
                },
                checkpoint_dir / "best_model.pth",
            )
            print(f"  *** New best! Acc={val_acc:.2f}% ***")

        # 保存最新模型
        torch.save(
            {
                "stage": stage,
                "epoch": epoch,
                "best_acc": best_state.get("best_acc", -1),
                "model": model_state_dict(model),
                "arcface": arcface.state_dict(),
                "center_loss": center_loss.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            checkpoint_dir / "latest_model.pth",
        )

    return best_state


# ============================================================
# 断点续训
# ============================================================

def find_resume_checkpoint(work_dir: Path) -> Path | None:
    checkpoint_dir = work_dir / "checkpoints"
    resume_path = checkpoint_dir / "resume_ckpt.pth"
    if resume_path.exists():
        return resume_path
    latest_path = checkpoint_dir / "latest_model.pth"
    if latest_path.exists():
        return latest_path
    return None


def resolve_resume_checkpoint(work_dir: Path) -> tuple[Path | None, dict[str, Any]]:
    """解析断点续训配置，返回 checkpoint 路径和元数据"""
    mode = RESUME_FROM_CHECKPOINT
    if mode == "auto":
        path = find_resume_checkpoint(work_dir)
        if path:
            print(f"[RESUME] Auto-discovered checkpoint: {path}")
        return path, {}

    if mode is False or mode is None:
        return None, {}

    if isinstance(mode, (str, Path)):
        p = Path(mode)
        if p.exists():
            return p, {}
        raise FileNotFoundError(f"Resume checkpoint not found: {p}")

    return None, {}


def save_resume_checkpoint(
    checkpoint_dir: Path,
    stage: str,
    epoch: int,
    best_state: dict[str, Any],
    model_state: dict[str, Any],
    arcface_state: dict[str, Any],
    center_loss_state: dict[str, Any],
    optimizer_state: dict[str, Any],
    history: list[dict[str, Any]],
) -> None:
    resume_path = checkpoint_dir / "resume_ckpt.pth"
    torch.save(
        {
            "stage": stage,
            "epoch": epoch,
            "best_state": best_state,
            "model_state_dict": model_state,
            "arcface_state_dict": arcface_state,
            "center_loss_state_dict": center_loss_state,
            "optimizer_state_dict": optimizer_state,
            "history": history,
        },
        resume_path,
    )


def load_resume_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    print(f"[RESUME] Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    return ckpt


# ============================================================
# Gallery 构建
# ============================================================

def normalize_vector(vector: torch.Tensor) -> torch.Tensor:
    return F.normalize(vector.unsqueeze(0), p=2, dim=1).squeeze(0)


@torch.no_grad()
def extract_embedding(
    model: PetFaceNetV2,
    image_path: Path,
    transform: transforms.Compose,
    device: torch.device,
) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    embedding = model(tensor).squeeze(0).cpu()
    return embedding


def build_gallery(
    model: PetFaceNetV2,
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
        records.append({
            "pet_id": pet_dir.name,
            "embedding": mean_embedding,
            "species": "cat",
            "created_at": int(time.time()),
            "metadata": {"image_count": len(embeddings)},
        })

    payload = {"backend": "json", "record_count": len(records), "records": records}
    save_json(gallery_path, payload)
    return {"registered": len(records), "failed": failed, "gallery_count": len(records)}


def zip_outputs(run_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=run_dir)
    print(f"[INFO] Output zip created: {zip_path}")


# ============================================================
# 主函数
# ============================================================

def main() -> None:
    import numpy as np  # 用于 cutmix

    seed_everything(SEED)
    print_gpu_info()

    device, gpu_count, batch_size, num_workers = configure_hardware()
    amp_enabled = resolve_amp_enabled()

    print(f"\n[CONFIG]")
    print(f"  IMG_SIZE: {IMG_SIZE}")
    print(f"  BATCH_SIZE: {batch_size}")
    print(f"  AMP: {amp_enabled}")
    print(f"  Label Smoothing: {LABEL_SMOOTHING}")
    print(f"  CutMix: {USE_CUTMIX}, MixUp: {USE_MIXUP}")

    # 路径设置
    dataset_root = resolve_cat_dataset_root()
    identity_root = discover_identity_root(dataset_root)

    print("=" * 80)
    print("DATASET")
    print("=" * 80)
    print(f"Dataset Root: {dataset_root}")
    print(f"Identity Root: {identity_root}")
    sample_dirs = [p.name for p in list(identity_root.iterdir())[:5] if p.is_dir()]
    print(f"Sample identities: {sample_dirs}")

    # 创建工作目录
    ensure_clean_dir(WORK_DIR)
    checkpoint_dir = WORK_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 检查断点续训
    resume_path, _ = resolve_resume_checkpoint(WORK_DIR)
    resume_state: dict[str, Any] = {}
    resume_epoch = 1
    resume_stage_idx = 0

    if resume_path:
        resume_state = load_resume_checkpoint(resume_path, device)
        resume_epoch = resume_state.get("epoch", 1) + 1
        print(f"[RESUME] Will resume from epoch {resume_epoch}")

    # 数据划分
    split_payload = build_split_payload(
        data_root=identity_root,
        min_images=MIN_IMAGES,
        val_per_id=VAL_PER_ID,
        open_set_ratio=OPEN_SET_RATIO,
        seed=SEED,
    )
    split_path = WORK_DIR / "split.json"
    save_json(split_path, split_payload)

    print("=" * 80)
    print("SPLIT SUMMARY")
    print("=" * 80)
    print(json.dumps({
        "num_classes": split_payload["num_classes"],
        "train_samples": len(split_payload["train"]),
        "val_samples": len(split_payload["val"]),
    }, indent=2))

    train_samples, val_samples, num_classes = load_split(identity_root, split_payload)
    train_loader, val_loader = build_loaders(train_samples, val_samples, batch_size, num_workers)

    # 模型初始化
    model = PetFaceNetV2(embedding_dim=EMBEDDING_SIZE).to(device)

    # 多卡支持
    if gpu_count > 1:
        model = nn.DataParallel(model, device_ids=list(range(gpu_count)))
        print(f"[INFO] DataParallel on {gpu_count} GPUs")

    arcface = ArcFaceWithSmoothing(
        num_classes=num_classes,
        feat_dim=EMBEDDING_SIZE,
        scale=ARC_SCALE,
        margin=ARC_MARGIN,
        label_smoothing=LABEL_SMOOTHING,
    ).to(device)

    center_loss = CenterLoss(num_classes=num_classes, feat_dim=EMBEDDING_SIZE).to(device)

    # 从断点恢复
    if resume_state:
        load_model_state(model, resume_state.get("model_state_dict", {}))
        arcface.load_state_dict(resume_state.get("arcface_state_dict", {}))
        center_loss.load_state_dict(resume_state.get("center_loss_state_dict", {}))

    best_state: dict[str, Any] = resume_state.get("best_state", {"best_acc": -1.0, "stage": None, "epoch": 0})
    history: list[dict[str, Any]] = resume_state.get("history", [])

    # 训练阶段
    stages = [
        ("A", STAGE_A_EPOCHS),
        ("B", STAGE_B_EPOCHS),
        ("C", STAGE_C_EPOCHS),
    ]

    for stage_idx, (stage, total_epochs) in enumerate(stages):
        if stage_idx < resume_stage_idx:
            continue
        if total_epochs <= 0:
            continue

        start_epoch = resume_epoch if stage_idx == resume_stage_idx else 1

        print(f"\n{'='*80}")
        print(f"STAGE {stage}: {total_epochs} epochs (starts from epoch {start_epoch})")
        print(f"{'='*80}")

        best_state = train_stage(
            stage=stage,
            model=model,
            arcface=arcface,
            center_loss=center_loss,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=total_epochs,
            checkpoint_dir=checkpoint_dir,
            best_state=best_state,
            history=history,
            amp_enabled=amp_enabled,
            start_epoch=start_epoch,
        )

        # 每个 stage 结束后保存断点
        save_resume_checkpoint(
            checkpoint_dir,
            stage=stage,
            epoch=total_epochs,
            best_state=best_state,
            model_state=model_state_dict(model),
            arcface_state=arcface.state_dict(),
            center_loss_state=center_loss.state_dict(),
            optimizer_state={},  # 简化，不保存优化器
            history=history,
        )

        resume_epoch = 1  # 下一个 stage 从头开始

    # 保存历史
    history_path = WORK_DIR / "training_history.json"
    save_json(history_path, {"history": history})

    # 加载最佳模型
    best_model_path = checkpoint_dir / "best_model.pth"
    latest_model_path = checkpoint_dir / "latest_model.pth"
    selected_ckpt = best_model_path if best_model_path.exists() else latest_model_path
    if selected_ckpt.exists():
        checkpoint = torch.load(selected_ckpt, map_location=device, weights_only=False)
        if "model" in checkpoint:
            load_model_state(model, checkpoint["model"])

    # 构建 Gallery
    gallery_path = WORK_DIR / "gallery.json"
    gallery_summary = None
    if not SKIP_GALLERY:
        gallery_summary = build_gallery(model, identity_root, gallery_path, device)

    # 汇总
    training_summary = {
        "num_classes": num_classes,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "best_acc": best_state.get("best_acc"),
        "best_stage": best_state.get("stage"),
        "best_epoch": best_state.get("epoch"),
        "stage_a_epochs": STAGE_A_EPOCHS,
        "stage_b_epochs": STAGE_B_EPOCHS,
        "stage_c_epochs": STAGE_C_EPOCHS,
        "img_size": IMG_SIZE,
        "batch_size": batch_size,
        "amp_enabled": amp_enabled,
    }
    save_json(checkpoint_dir / "training_summary.json", training_summary)

    run_summary = {
        "dataset_root": str(dataset_root),
        "identity_root": str(identity_root),
        "work_dir": str(WORK_DIR),
        "training_summary": training_summary,
        "gallery_summary": gallery_summary,
    }
    save_json(WORK_DIR / "kaggle_run_summary.json", run_summary)

    # 打包输出
    zip_outputs(WORK_DIR, ZIP_PATH)

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print("=" * 80)
    print(f"Best Accuracy: {best_state.get('best_acc', 'N/A'):.2f}%")
    print(f"Best Stage/Epoch: {best_state.get('stage')}/{best_state.get('epoch')}")
    print(f"Outputs: {WORK_DIR}")
    print(f"Artifact: {ZIP_PATH}")


if __name__ == "__main__":
    main()
