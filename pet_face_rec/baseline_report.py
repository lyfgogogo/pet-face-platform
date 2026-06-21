"""Audit the current PetFace mainline and print a baseline report."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from configs.config import (
    AI_SERVICE_PORT,
    API_PORT,
    APP_ENV,
    AUTO_NOTIFY_THRESHOLD,
    CHECKPOINT_DIR,
    DATA_DIR,
    DETECTOR_CKPT,
    GALLERY_BACKEND,
    GALLERY_PATH,
    MANUAL_REVIEW_THRESHOLD,
    PETFACE_CAT_DIR,
    PETFACE_SPLIT_FILE,
    RECOGNIZER_CKPT,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REQUIRED_ENV_KEYS = (
    "PETFACE_WEB_PORT",
    "PETFACE_BACKEND_PORT",
    "PETFACE_AI_PORT",
    "PETFACE_MINIO_API_PORT",
    "PETFACE_MINIO_CONSOLE_PORT",
    "PETFACE_MYSQL_PORT",
    "PETFACE_DETECTOR_CKPT",
    "PETFACE_RECOGNIZER_CKPT",
    "PETFACE_GALLERY_JSON",
    "PETFACE_GALLERY_BACKEND",
    "PETFACE_AUTO_NOTIFY_THRESHOLD",
    "PETFACE_MANUAL_REVIEW_THRESHOLD",
)


def _git_status(repo_root: Path) -> dict[str, Any]:
    result = subprocess.run(
        ["git", "status", "--short"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return {"available": False, "error": result.stderr.strip()}

    lines = [line.rstrip() for line in result.stdout.splitlines() if line.strip()]
    categories: Counter[str] = Counter()
    for line in lines:
        code = line[:2]
        if "?" in code:
            categories["untracked"] += 1
        if "D" in code:
            categories["deleted"] += 1
        if "M" in code:
            categories["modified"] += 1
        if "A" in code:
            categories["added"] += 1
        if "R" in code:
            categories["renamed"] += 1

    return {
        "available": True,
        "dirty": bool(lines),
        "counts": dict(categories),
        "sample": lines[:20],
        "total_entries": len(lines),
    }


def _count_dataset(root: Path) -> dict[str, Any]:
    if not root.exists():
        return {"exists": False}

    class_dirs = sorted([path for path in root.iterdir() if path.is_dir()])
    image_count = 0
    non_empty_classes = 0
    sample_classes: list[dict[str, Any]] = []
    for class_dir in class_dirs:
        class_images = [
            item for item in class_dir.iterdir()
            if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
        ]
        if class_images:
            non_empty_classes += 1
            image_count += len(class_images)
        if len(sample_classes) < 8:
            sample_classes.append({"name": class_dir.name, "images": len(class_images)})

    return {
        "exists": True,
        "class_dir_count": len(class_dirs),
        "non_empty_class_count": non_empty_classes,
        "image_count": image_count,
        "split_file_exists": PETFACE_SPLIT_FILE.exists(),
        "sample_classes": sample_classes,
    }


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint_info(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else None,
    }


def _env_example_status(repo_root: Path) -> dict[str, Any]:
    env_example = repo_root / ".env.example"
    if not env_example.exists():
        return {"exists": False, "missing_keys": list(REQUIRED_ENV_KEYS)}

    declared: set[str] = set()
    for raw_line in env_example.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        if key:
            declared.add(key)

    return {
        "exists": True,
        "missing_keys": [key for key in REQUIRED_ENV_KEYS if key not in declared],
    }


def _infer_model_stage(
    training_summary: dict[str, Any],
    dataset_summary: dict[str, Any],
) -> dict[str, str]:
    num_classes = int(training_summary.get("num_classes", 0) or 0)
    dataset_classes = int(dataset_summary.get("class_dir_count", 0) or 0)

    if num_classes and num_classes <= 20 and dataset_classes and dataset_classes <= 20:
        return {
            "stage": "bootstrap_baseline",
            "reason": (
                "Inference from local files: recognizer training summary reports a small class "
                "count that still matches the bootstrap folder layout instead of an identity-scale run."
            ),
        }

    if num_classes <= 0:
        return {
            "stage": "unknown",
            "reason": "No usable training summary was found.",
        }

    return {
        "stage": "identity_candidate",
        "reason": "The class count no longer looks like the local bootstrap baseline.",
    }


def build_report(repo_root: Path) -> dict[str, Any]:
    training_summary = _read_json(CHECKPOINT_DIR / "petface_training" / "training_summary.json")
    dataset_summary = _count_dataset(PETFACE_CAT_DIR)
    return {
        "project": {
            "repo_root": str(repo_root),
            "app_env": APP_ENV,
            "local_backend_port": API_PORT,
            "local_ai_port": AI_SERVICE_PORT,
        },
        "git": _git_status(repo_root),
        "env_example": _env_example_status(repo_root),
        "runtime": {
            "gallery_backend": GALLERY_BACKEND,
            "gallery_path": str(GALLERY_PATH),
            "auto_notify_threshold": AUTO_NOTIFY_THRESHOLD,
            "manual_review_threshold": MANUAL_REVIEW_THRESHOLD,
        },
        "checkpoints": {
            "detector": _checkpoint_info(DETECTOR_CKPT),
            "recognizer": _checkpoint_info(RECOGNIZER_CKPT),
            "gallery_json": _checkpoint_info(GALLERY_PATH),
        },
        "data": {
            "root": str(DATA_DIR),
            "petface_cat": dataset_summary,
        },
        "training_summary": training_summary,
        "assessment": _infer_model_stage(training_summary, dataset_summary),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the current PetFace baseline")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    report = build_report(repo_root)
    payload = json.dumps(report, ensure_ascii=False, indent=2)

    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = (repo_root / output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")

    print(payload)


if __name__ == "__main__":
    main()
