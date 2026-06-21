"""Promote a completed identity training run into the active runtime paths."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _load_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Training summary not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_identity_candidate(summary: dict[str, Any], force: bool) -> None:
    num_classes = int(summary.get("num_classes", 0) or 0)
    if num_classes > 20 or force:
        return
    raise SystemExit(
        "The training summary still looks like a bootstrap-scale run "
        f"(num_classes={num_classes}). Pass --force to promote it anyway."
    )


def _copy_if_exists(source: Path, destination: Path) -> None:
    if not source.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _rebuild_gallery(
    repo_root: Path,
    target_dir: Path,
    identity_root: Path,
) -> None:
    env = os.environ.copy()
    env["PETFACE_GALLERY_BACKEND"] = "json"
    env["PETFACE_GALLERY_JSON"] = str(target_dir / "gallery.json")

    command = [
        sys.executable,
        "infer_with_detector.py",
        "build",
        "--data_dir",
        str(identity_root),
        "--ckpt",
        str(target_dir / "best_model.pth"),
        "--gallery_backend",
        "json",
    ]
    subprocess.run(command, cwd=str(repo_root), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Promote a completed Kaggle identity run into checkpoints/petface_training"
    )
    parser.add_argument("--run-dir", required=True, help="Run directory that contains checkpoints/")
    parser.add_argument(
        "--target-dir",
        default="checkpoints/petface_training",
        help="Destination for active recognizer artifacts",
    )
    parser.add_argument(
        "--identity-root",
        default=None,
        help="Identity dataset root used to rebuild gallery.json",
    )
    parser.add_argument("--skip-gallery", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_absolute():
        run_dir = (repo_root / run_dir).resolve()

    checkpoints_dir = run_dir / "checkpoints"
    if not checkpoints_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoints_dir}")

    target_dir = Path(args.target_dir).expanduser()
    if not target_dir.is_absolute():
        target_dir = (repo_root / target_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    best_model = checkpoints_dir / "best_model.pth"
    latest_model = checkpoints_dir / "latest_model.pth"
    training_summary_path = checkpoints_dir / "training_summary.json"
    run_summary_path = run_dir / "kaggle_run_summary.json"

    if not best_model.exists():
        raise FileNotFoundError(f"best_model.pth not found under {checkpoints_dir}")

    summary = _load_summary(training_summary_path)
    _assert_identity_candidate(summary, force=args.force)

    _copy_if_exists(best_model, target_dir / "best_model.pth")
    _copy_if_exists(latest_model, target_dir / "latest_model.pth")
    _copy_if_exists(training_summary_path, target_dir / "training_summary.json")
    _copy_if_exists(run_summary_path, target_dir / "kaggle_run_summary.json")
    _copy_if_exists(run_dir / "split.json", target_dir / "split.json")

    if not args.skip_gallery:
        if not args.identity_root:
            raise SystemExit("--identity-root is required unless --skip-gallery is used.")
        identity_root = Path(args.identity_root).expanduser()
        if not identity_root.is_absolute():
            identity_root = (repo_root / identity_root).resolve()
        _rebuild_gallery(repo_root, target_dir, identity_root)

    result = {
        "run_dir": str(run_dir),
        "target_dir": str(target_dir),
        "gallery_rebuilt": not args.skip_gallery,
        "training_summary": summary,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
