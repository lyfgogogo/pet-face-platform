"""Three-stage warm-start training for the cat-face CBAM recognizer."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from configs.config import (
    ARC_MARGIN,
    ARC_SCALE,
    CENTER_LOSS_WEIGHT,
    EMBEDDING_SIZE,
    PETFACE_SPLIT_FILE,
)
from models.arcface import ArcFace
from models.center_loss import CenterLoss
from models.petfacenet_cbam import PetFaceNetCBAM


def train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.RandomCrop(112),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(0.3, 0.3, 0.2, 0.05),
            transforms.RandomRotation(15),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
        ]
    )


def val_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )


@dataclass
class Sample:
    path: str
    label: int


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


def _discover_split_from_folders(data_dir: Path) -> dict[str, list[Sample]]:
    classes = sorted([item for item in data_dir.iterdir() if item.is_dir()])
    rng = random.Random(42)
    train_samples: list[Sample] = []
    val_samples: list[Sample] = []
    for label, class_dir in enumerate(classes):
        class_samples: list[Sample] = []
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            class_samples.append(Sample(path=str(image_path), label=label))

        rng.shuffle(class_samples)
        if len(class_samples) <= 1:
            split_index = len(class_samples)
        else:
            split_index = max(1, int(len(class_samples) * 0.8))
            split_index = min(split_index, len(class_samples) - 1)

        train_samples.extend(class_samples[:split_index])
        val_samples.extend(class_samples[split_index:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return {"train": train_samples, "val": val_samples}


def load_split(
    data_dir: str | Path,
    split_file: str | Path | None,
) -> tuple[list[Sample], list[Sample], int]:
    data_root = Path(data_dir)
    if split_file and Path(split_file).exists():
        raw = json.loads(Path(split_file).read_text(encoding="utf-8"))
        train_samples = [
            Sample(
                path=str((data_root / item["path"]).resolve())
                if not Path(item["path"]).is_absolute()
                else item["path"],
                label=int(item["label"]),
            )
            for item in raw["train"]
        ]
        val_samples = [
            Sample(
                path=str((data_root / item["path"]).resolve())
                if not Path(item["path"]).is_absolute()
                else item["path"],
                label=int(item["label"]),
            )
            for item in raw["val"]
        ]
        num_classes = int(
            raw.get(
                "num_classes",
                len({sample.label for sample in train_samples + val_samples}),
            )
        )
        return train_samples, val_samples, num_classes

    discovered = _discover_split_from_folders(data_root)
    num_classes = len({sample.label for sample in discovered["train"] + discovered["val"]})
    return discovered["train"], discovered["val"], num_classes


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def model_state_dict(model: nn.Module) -> dict[str, object]:
    return unwrap_model(model).state_dict()


def load_model_state(model: nn.Module, state_dict: dict[str, object]) -> None:
    unwrap_model(model).load_state_dict(state_dict, strict=False)


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(path)


def save_torch_checkpoint(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, temp_path)
    temp_path.replace(path)


def load_checkpoint_state(path: Path, device: torch.device) -> dict[str, object]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    return checkpoint if isinstance(checkpoint, dict) else {"model": checkpoint}


def capture_rng_state() -> dict[str, object]:
    state: dict[str, object] = {
        "python_random_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, object] | None) -> None:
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


def serialize_stage_plan(stage_plan: list[tuple[str, int]]) -> list[dict[str, object]]:
    return [{"stage": stage, "epochs": epochs} for stage, epochs in stage_plan]


def deserialize_stage_plan(payload: object) -> list[tuple[str, int]]:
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


def checkpoint_best_state(checkpoint: dict[str, object]) -> dict[str, object]:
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


def resolve_resume_candidates(output_dir: Path, resume_arg: str) -> list[Path]:
    if resume_arg.lower() == "none":
        return []

    raw_candidates: list[Path] = []
    if resume_arg.lower() != "auto":
        override = Path(resume_arg)
        if override.is_dir():
            raw_candidates.extend([override / "latest_model.pth", override / "best_model.pth"])
        else:
            raw_candidates.append(override)

    raw_candidates.extend([output_dir / "latest_model.pth", output_dir / "best_model.pth"])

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
    output_dir: Path,
    device: torch.device,
    resume_arg: str,
) -> tuple[Path | None, dict[str, object] | None]:
    for candidate in resolve_resume_candidates(output_dir, resume_arg):
        if not candidate.exists():
            continue
        try:
            checkpoint = load_checkpoint_state(candidate, device)
        except Exception as exc:
            print(f"Failed to load resume checkpoint {candidate}: {exc}")
            continue
        if "model" not in checkpoint:
            print(f"Resume checkpoint missing model weights: {candidate}")
            continue
        print(f"Loaded resume checkpoint from {candidate}")
        return candidate, checkpoint
    return None, None


def save_training_sidecars(
    output_dir: Path,
    history: list[dict[str, object]],
    best_state: dict[str, object],
    stage: str,
    epoch: int,
    stage_epochs: int,
    resumed_from: str | None,
) -> None:
    save_json(output_dir / "training_history.json", {"history": history})
    save_json(
        output_dir / "training_state.json",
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


def resolve_num_workers(gpu_count: int) -> int:
    cpu_count = os.cpu_count() or 2
    if gpu_count <= 0:
        return 0
    return min(8, max(2, min(cpu_count, gpu_count * 4)))


def resolve_effective_batch_size(base_batch_size: int, gpu_count: int) -> int:
    if gpu_count > 1:
        return base_batch_size * gpu_count
    return base_batch_size


def resolve_amp_enabled(gpu_count: int, use_data_parallel: bool) -> bool:
    if not torch.cuda.is_available():
        return False
    if use_data_parallel:
        return False
    return True


def freeze_layers(model: nn.Module, stage: str) -> None:
    model = unwrap_model(model)
    if stage == "A":
        for name, parameter in model.named_parameters():
            parameter.requires_grad = "embedding_head" in name
    elif stage == "B":
        for parameter in model.parameters():
            parameter.requires_grad = True
    elif stage == "C":
        for name, parameter in model.named_parameters():
            parameter.requires_grad = not (
                name.startswith("layer1") or name.startswith("layer2")
            )
    else:
        raise ValueError(f"Unknown stage: {stage}")


def stage_lr(stage: str) -> float:
    return {"A": 1e-3, "B": 5e-4, "C": 1e-5}[stage]


def build_loaders(
    train_samples: list[Sample],
    val_samples: list[Sample],
    train_batch_size: int,
    val_batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    common_loader_kwargs: dict[str, object] = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        common_loader_kwargs["persistent_workers"] = True
        common_loader_kwargs["prefetch_factor"] = 4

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


def evaluate(
    model: PetFaceNetCBAM,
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
            images = images.to(device)
            labels = labels.to(device)
            embeddings = eval_model(images)
            arc_loss = arcface(embeddings, labels)
            ctr_loss = center_loss(embeddings, labels) * CENTER_LOSS_WEIGHT
            total_loss += float((arc_loss + ctr_loss).item())
            cosine = torch.nn.functional.linear(
                embeddings, torch.nn.functional.normalize(arcface.weight, p=2, dim=1)
            )
            predictions = cosine.argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += int(labels.size(0))
    return total_loss / max(len(loader), 1), 100.0 * correct / max(total, 1)


def train_stage(
    stage: str,
    model: PetFaceNetCBAM,
    arcface: ArcFace,
    center_loss: CenterLoss,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    checkpoint_dir: Path,
    best_state: dict[str, object],
    amp_enabled: bool,
    history: list[dict[str, object]],
    stage_plan: list[tuple[str, int]],
    num_classes: int,
    resume_checkpoint: dict[str, object] | None = None,
    resumed_from: str | None = None,
) -> dict[str, object]:
    freeze_layers(model, stage)
    trainable_model_params = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_model_params + list(arcface.parameters()),
        lr=stage_lr(stage),
        weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 1

    if resume_checkpoint is not None:
        if "optimizer" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        if "scheduler" in resume_checkpoint:
            scheduler.load_state_dict(resume_checkpoint["scheduler"])
        if amp_enabled and resume_checkpoint.get("scaler") is not None:
            scaler.load_state_dict(resume_checkpoint["scaler"])
        restore_rng_state(resume_checkpoint.get("rng_state"))  # type: ignore[arg-type]
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        print(f"Resuming Stage {stage} from epoch {start_epoch}/{epochs}")

    if start_epoch > epochs:
        print(f"Stage {stage} already completed at epoch {start_epoch - 1}; skipping.")
        return best_state

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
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
        print(
            f"[Stage {stage}] epoch={epoch:03d}/{epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.2f}"
        )

        history.append(
            {
                "stage": stage,
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 4),
            }
        )

        if val_acc > float(best_state["best_acc"]):
            best_state["best_acc"] = val_acc
            best_state["stage"] = stage
            best_state["epoch"] = epoch
            best_checkpoint = {
                "format_version": 2,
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
            "format_version": 2,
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
            output_dir=checkpoint_dir,
            history=history,
            best_state=best_state,
            stage=stage,
            epoch=epoch,
            stage_epochs=epochs,
            resumed_from=resumed_from,
        )
    return best_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Train cat recognizer with staged warm-start training")
    parser.add_argument("--data_dir", default="data/petface_cat")
    parser.add_argument("--split_file", default=str(PETFACE_SPLIT_FILE))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--stage_a_epochs", type=int, default=10)
    parser.add_argument("--stage_b_epochs", type=int, default=80)
    parser.add_argument("--stage_c_epochs", type=int, default=20)
    parser.add_argument(
        "--pretrained",
        default="checkpoints/bootstrap_pretrained/best_model.pth",
        help="Optional bootstrap warm-start checkpoint.",
    )
    parser.add_argument("--output_dir", default="checkpoints/petface_training")
    parser.add_argument(
        "--resume",
        default="auto",
        help="Resume source: 'auto', 'none', or a checkpoint/output directory path.",
    )
    parser.add_argument(
        "--reset_output_dir",
        action="store_true",
        help="Delete the output directory before starting a fresh training run.",
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_data_parallel = device.type == "cuda" and gpu_count > 1
    amp_enabled = resolve_amp_enabled(gpu_count, use_data_parallel)
    train_batch_size = resolve_effective_batch_size(args.batch_size, gpu_count)
    val_batch_size = args.batch_size
    num_workers = resolve_num_workers(gpu_count)
    train_samples, val_samples, num_classes = load_split(args.data_dir, args.split_file)
    repo_root = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir)
    if args.reset_output_dir and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = build_loaders(
        train_samples,
        val_samples,
        train_batch_size,
        val_batch_size,
        num_workers,
    )

    model = PetFaceNetCBAM(embedding_dim=EMBEDDING_SIZE).to(device)
    arcface = ArcFace(
        num_classes=num_classes,
        feat_dim=EMBEDDING_SIZE,
        scale=ARC_SCALE,
        margin=ARC_MARGIN,
    ).to(device)
    center_loss = CenterLoss(
        num_classes=num_classes, feat_dim=EMBEDDING_SIZE, alpha=0.5
    ).to(device)

    resume_path, resume_checkpoint = load_resume_checkpoint(output_dir, device, args.resume)
    if resume_checkpoint is not None:
        resume_num_classes = int(resume_checkpoint.get("num_classes", num_classes))
        if resume_num_classes != num_classes:
            raise RuntimeError(
                "Resume checkpoint num_classes does not match the current split. "
                f"checkpoint={resume_num_classes}, split={num_classes}"
            )
        load_model_state(model, resume_checkpoint["model"])  # type: ignore[arg-type]
        if "arcface" in resume_checkpoint:
            arcface.load_state_dict(resume_checkpoint["arcface"])  # type: ignore[arg-type]
        if "center_loss" in resume_checkpoint:
            center_loss.load_state_dict(resume_checkpoint["center_loss"])  # type: ignore[arg-type]
        history = list(resume_checkpoint.get("history", []))  # type: ignore[arg-type]
        best_state = checkpoint_best_state(resume_checkpoint)
        stage_plan = deserialize_stage_plan(resume_checkpoint.get("stage_plan"))
        if not stage_plan:
            stage_plan = [("A", 0), ("B", args.stage_b_epochs), ("C", args.stage_c_epochs)]
        print(
            f"Resume progress: stage={resume_checkpoint.get('stage')} "
            f"epoch={resume_checkpoint.get('epoch')} best_acc={best_state['best_acc']}"
        )
    else:
        warmstart_checkpoint_path = Path(args.pretrained)
        if not warmstart_checkpoint_path.is_absolute():
            warmstart_checkpoint_path = (repo_root / warmstart_checkpoint_path).resolve()
        loaded_pretrained = False
        if warmstart_checkpoint_path.exists():
            checkpoint = torch.load(
                warmstart_checkpoint_path, map_location=device, weights_only=False
            )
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
            print(f"Loaded warm-start checkpoint from {warmstart_checkpoint_path}")
            loaded_pretrained = True
        stage_a_epochs = args.stage_a_epochs if loaded_pretrained else 0
        if args.stage_a_epochs > 0 and not loaded_pretrained:
            print(
                f"Warm-start checkpoint not found at {warmstart_checkpoint_path}; "
                "disabling Stage A."
            )
        history = []
        best_state = {"best_acc": 0.0, "stage": None, "epoch": 0}
        stage_plan = [
            ("A", stage_a_epochs),
            ("B", args.stage_b_epochs),
            ("C", args.stage_c_epochs),
        ]

    if use_data_parallel:
        model = nn.DataParallel(model, device_ids=list(range(gpu_count)))
        print(
            f"Using DataParallel across {gpu_count} GPUs "
            f"(train_batch_size={train_batch_size}, val_batch_size={val_batch_size}, "
            f"num_workers={num_workers}, amp_enabled={amp_enabled})"
        )

    resume_stage_index = stage_index(stage_plan, resume_checkpoint.get("stage") if resume_checkpoint else None)
    resume_epoch = int(resume_checkpoint.get("epoch", 0)) if resume_checkpoint else 0
    resumed_from = str(resume_path) if resume_path else None

    for stage, epochs in stage_plan:
        if epochs <= 0:
            continue
        current_stage_index = stage_index(stage_plan, stage)
        stage_resume_checkpoint = None
        if resume_checkpoint is not None:
            if current_stage_index < resume_stage_index:
                print(f"Skipping completed stage {stage} from resume checkpoint.")
                continue
            if current_stage_index == resume_stage_index:
                if resume_epoch >= epochs:
                    print(f"Stage {stage} already finished in resume checkpoint.")
                    continue
                stage_resume_checkpoint = resume_checkpoint
        best_state = train_stage(
            stage,
            model,
            arcface,
            center_loss,
            train_loader,
            val_loader,
            device,
            epochs,
            output_dir,
            best_state,
            amp_enabled,
            history,
            stage_plan,
            num_classes,
            stage_resume_checkpoint,
            resumed_from,
        )

    summary = {
        "num_classes": num_classes,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "gpu_count": gpu_count,
        "train_batch_size": train_batch_size,
        "val_batch_size": val_batch_size,
        "num_workers": num_workers,
        "amp_enabled": amp_enabled,
        "stage_a_epochs": dict(stage_plan).get("A", 0),
        "stage_b_epochs": dict(stage_plan).get("B", 0),
        "stage_c_epochs": dict(stage_plan).get("C", 0),
        "best_acc": best_state["best_acc"],
        "best_stage": best_state["stage"],
        "best_epoch": best_state["epoch"],
        "resume_checkpoint": resumed_from,
    }
    save_json(output_dir / "training_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
