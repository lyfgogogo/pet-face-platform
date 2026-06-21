"""One-command Kaggle GPU training entry for the Cat Individual Images dataset.

This script is designed for Kaggle Notebooks where the dataset is mounted under
`/kaggle/input/...` and the outputs should be written to `/kaggle/working/...`.
It prepares an identity split, launches recognizer training, and optionally
builds a JSON gallery from the resulting checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_KAGGLE_DATASET_ROOT = Path("/kaggle/input/cat-individuals")
DEFAULT_KAGGLE_DATASET_CANDIDATES = [
    Path("/kaggle/input/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset"),
]
DEFAULT_WORK_DIR = Path("/kaggle/working/petface_cat_individual_run")


def count_images_in_dir(path: Path) -> int:
    return sum(1 for file in path.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES)


def resolve_dataset_root(dataset_root: Path) -> Path:
    if dataset_root.exists():
        return dataset_root

    for candidate in DEFAULT_KAGGLE_DATASET_CANDIDATES:
        if candidate.exists():
            return candidate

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
            return discovered[0]

    raise FileNotFoundError(
        "Dataset root does not exist and no Kaggle cat-individuals mount was auto-discovered. "
        "Please pass --dataset-root explicitly."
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
            num_images = count_images_in_dir(child)
            if num_images > 0:
                identity_dirs += 1
                image_count += num_images

        if identity_dirs >= min_id_dirs:
            candidates.append((identity_dirs, image_count, path))

    if not candidates:
        raise FileNotFoundError(
            "Could not auto-discover an identity dataset root. "
            "Please pass --identity-root explicitly."
        )

    candidates.sort(key=lambda item: (item[0], item[1], -len(item[2].parts)), reverse=True)
    return candidates[0][2]


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def run_command(command: list[str], cwd: Path) -> None:
    print("\n[RUN]", " ".join(command))
    subprocess.run(command, cwd=str(cwd), check=True)


def latest_summary(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the cat recognizer on Kaggle using Cat Individual Images")
    parser.add_argument("--dataset-root", default=str(DEFAULT_KAGGLE_DATASET_ROOT))
    parser.add_argument("--identity-root", default=None, help="Folder containing one subdirectory per cat ID")
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--val-per-id", type=int, default=2)
    parser.add_argument("--open-set-ratio", type=float, default=0.15)
    parser.add_argument("--min-images", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stage-a-epochs", type=int, default=3)
    parser.add_argument("--stage-b-epochs", type=int, default=20)
    parser.add_argument("--stage-c-epochs", type=int, default=5)
    parser.add_argument(
        "--pretrained",
        default="checkpoints/bootstrap_pretrained/best_model.pth",
        help="Optional bootstrap warm-start checkpoint. If missing, stage A is disabled automatically.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-gallery", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    dataset_root = resolve_dataset_root(Path(args.dataset_root)).resolve()

    identity_root = Path(args.identity_root).resolve() if args.identity_root else discover_identity_root(dataset_root)
    work_dir = Path(args.work_dir).resolve()
    ensure_clean_dir(work_dir)

    split_path = work_dir / "split.json"
    output_dir = work_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    pretrained_path = Path(args.pretrained)
    if not pretrained_path.is_absolute():
        pretrained_path = (repo_root / pretrained_path).resolve()
    stage_a_epochs = args.stage_a_epochs if pretrained_path.exists() else 0

    prepare_cmd = [
        sys.executable,
        "prepare_identity_split.py",
        "--data_root",
        str(identity_root),
        "--output",
        str(split_path),
        "--min_images",
        str(args.min_images),
        "--val_per_id",
        str(args.val_per_id),
        "--open_set_ratio",
        str(args.open_set_ratio),
        "--seed",
        str(args.seed),
    ]
    run_command(prepare_cmd, cwd=repo_root)

    train_cmd = [
        sys.executable,
        "train_cbam_official.py",
        "--data_dir",
        str(identity_root),
        "--split_file",
        str(split_path),
        "--batch_size",
        str(args.batch_size),
        "--stage_a_epochs",
        str(stage_a_epochs),
        "--stage_b_epochs",
        str(args.stage_b_epochs),
        "--stage_c_epochs",
        str(args.stage_c_epochs),
        "--output_dir",
        str(output_dir),
    ]
    if pretrained_path.exists():
        train_cmd.extend(["--pretrained", str(pretrained_path)])
    run_command(train_cmd, cwd=repo_root)

    gallery_path = work_dir / "gallery.json"
    if not args.skip_gallery:
        env = os.environ.copy()
        env["PETFACE_GALLERY_JSON"] = str(gallery_path)
        env["PETFACE_GALLERY_BACKEND"] = "json"
        print("\n[RUN]", " ".join(
            [
                sys.executable,
                "infer_with_detector.py",
                "build",
                "--data_dir",
                str(identity_root),
                "--ckpt",
                str(output_dir / "best_model.pth"),
                "--gallery_backend",
                "json",
            ]
        ))
        subprocess.run(
            [
                sys.executable,
                "infer_with_detector.py",
                "build",
                "--data_dir",
                str(identity_root),
                "--ckpt",
                str(output_dir / "best_model.pth"),
                "--gallery_backend",
                "json",
            ],
            cwd=str(repo_root),
            env=env,
            check=True,
        )

    summary = {
        "dataset_root": str(dataset_root),
        "identity_root": str(identity_root),
        "work_dir": str(work_dir),
        "split_file": str(split_path),
        "checkpoint_dir": str(output_dir),
        "gallery_path": str(gallery_path) if gallery_path.exists() else None,
        "stage_a_epochs": stage_a_epochs,
        "stage_b_epochs": args.stage_b_epochs,
        "stage_c_epochs": args.stage_c_epochs,
        "training_summary": latest_summary(output_dir / "training_summary.json"),
    }
    summary_path = work_dir / "kaggle_run_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[KAGGLE SUMMARY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
