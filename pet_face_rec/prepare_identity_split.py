"""Build train/val/open-set splits for cat identity datasets.

Expected input layout:

    data_root/
      cat_0001/
        a.jpg
        b.jpg
      cat_0002/
        c.jpg
        d.jpg

The output `split.json` is compatible with `train_cbam_official.py` for the
`train` and `val` sections. The optional `open_set` section is kept for future
threshold calibration and evaluation workflows.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_identity_folders(data_root: Path, min_images: int) -> list[tuple[str, list[Path]]]:
    identities: list[tuple[str, list[Path]]] = []
    for class_dir in sorted(path for path in data_root.iterdir() if path.is_dir()):
        images = sorted(
            image_path
            for image_path in class_dir.iterdir()
            if image_path.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(images) < min_images:
            continue
        identities.append((class_dir.name, images))
    return identities


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare split.json for cat identity training")
    parser.add_argument("--data_root", required=True, help="Root folder grouped by cat_id")
    parser.add_argument("--output", default=None, help="Output split.json path")
    parser.add_argument("--min_images", type=int, default=4)
    parser.add_argument("--val_per_id", type=int, default=2)
    parser.add_argument(
        "--open_set_ratio",
        type=float,
        default=0.15,
        help="Fraction of identities reserved as unseen open-set evaluation IDs",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    output_path = (
        Path(args.output).resolve()
        if args.output
        else (data_root / "split.json").resolve()
    )
    rng = random.Random(args.seed)

    identities = collect_identity_folders(data_root, min_images=args.min_images)
    if not identities:
        raise SystemExit("No usable identity folders were found.")

    identity_names = [name for name, _ in identities]
    rng.shuffle(identity_names)
    open_set_count = max(1, int(len(identity_names) * args.open_set_ratio))
    open_set_ids = set(identity_names[:open_set_count])

    closed_set = [(name, images) for name, images in identities if name not in open_set_ids]
    class_to_idx = {name: idx for idx, (name, _) in enumerate(sorted(closed_set))}

    train_entries: list[dict[str, object]] = []
    val_entries: list[dict[str, object]] = []
    open_set_entries: list[dict[str, object]] = []

    for name, images in identities:
        rel_paths = [str(path.relative_to(data_root)).replace("\\", "/") for path in images]
        if name in open_set_ids:
            open_set_entries.extend(
                {
                    "path": rel_path,
                    "identity": name,
                }
                for rel_path in rel_paths
            )
            continue

        rng.shuffle(rel_paths)
        val_paths = rel_paths[: args.val_per_id]
        train_paths = rel_paths[args.val_per_id :]
        label = class_to_idx[name]
        train_entries.extend(
            {
                "path": rel_path,
                "label": label,
                "identity": name,
            }
            for rel_path in train_paths
        )
        val_entries.extend(
            {
                "path": rel_path,
                "label": label,
                "identity": name,
            }
            for rel_path in val_paths
        )

    payload = {
        "num_classes": len(class_to_idx),
        "class_to_idx": class_to_idx,
        "train": train_entries,
        "val": val_entries,
        "open_set": open_set_entries,
        "meta": {
            "seed": args.seed,
            "min_images": args.min_images,
            "val_per_id": args.val_per_id,
            "open_set_ratio": args.open_set_ratio,
        },
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(output_path),
                "num_classes": payload["num_classes"],
                "train_samples": len(train_entries),
                "val_samples": len(val_entries),
                "open_set_samples": len(open_set_entries),
                "open_set_ids": len(open_set_ids),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
