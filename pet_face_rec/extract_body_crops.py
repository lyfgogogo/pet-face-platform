"""Extract whole-body pet crops from a dataset using YOLOv8.

Processes an identity-structured dataset (subdirectories per pet) and extracts
body crops using YOLOv8 detection. Output can be used for body recognition training.

Usage (local):
    python extract_body_crops.py --input data/petface_cat --output data/petface_body_cat

Usage (Kaggle):
    python extract_body_crops.py \\
        --input /kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset \\
        --output /kaggle/working/body_crops
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract body crops from pet dataset using YOLOv8"
    )
    parser.add_argument(
        "--input", required=True,
        help="Root of identity dataset (subdirectories per pet)",
    )
    parser.add_argument(
        "--output", required=True,
        help="Output directory for body crops (same structure as input)",
    )
    parser.add_argument(
        "--conf", type=float, default=0.3,
        help="YOLOv8 confidence threshold (default: 0.3)",
    )
    parser.add_argument(
        "--padding", type=float, default=0.08,
        help="Padding ratio around bounding box (default: 0.08)",
    )
    parser.add_argument(
        "--min_size", type=int, default=50,
        help="Minimum crop size in pixels (default: 50)",
    )
    parser.add_argument(
        "--model", default="yolov8n.pt",
        help="YOLOv8 model name (default: yolov8n.pt)",
    )
    args = parser.parse_args()

    input_root = Path(args.input)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    if not input_root.exists():
        print(f"ERROR: Input directory does not exist: {input_root}")
        return

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed. Run: pip install ultralytics")
        return

    print(f"Loading {args.model}...")
    model = YOLO(args.model)

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    pet_dirs = sorted([d for d in input_root.iterdir() if d.is_dir()])
    print(f"Found {len(pet_dirs)} pet directories in {input_root}")

    stats: dict[str, int] = {
        "total_images": 0,
        "body_cropped": 0,
        "no_detection": 0,
        "too_small": 0,
        "error": 0,
        "pets_with_crops": 0,
    }
    details: list[dict] = []
    t_start = time.time()

    for pet_idx, pet_dir in enumerate(pet_dirs, 1):
        pet_id = pet_dir.name
        out_dir = output_root / pet_id
        out_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(
            [f for f in pet_dir.iterdir() if f.suffix.lower() in img_exts]
        )
        cropped_count = 0

        for img_path in images:
            stats["total_images"] += 1
            try:
                image = Image.open(img_path).convert("RGB")
                w, h = image.size
            except Exception:
                stats["error"] += 1
                continue

            # Run YOLOv8 inference
            preds = model(image, verbose=False, conf=args.conf)
            best_box = None
            best_conf = 0.0

            for box in preds[0].boxes:
                cls_id = int(box.cls[0])
                if cls_id not in (15, 16):  # cat=15, dog=16
                    continue
                conf = float(box.conf[0])
                if conf > best_conf:
                    best_conf = conf
                    best_box = [int(v) for v in box.xyxy[0].tolist()]

            if best_box is None:
                stats["no_detection"] += 1
                continue

            # Apply padding
            x1, y1, x2, y2 = best_box
            pad_x = int((x2 - x1) * args.padding)
            pad_y = int((y2 - y1) * args.padding)
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)

            crop = image.crop((x1, y1, x2, y2))
            if crop.size[0] < args.min_size or crop.size[1] < args.min_size:
                stats["too_small"] += 1
                continue

            crop.save(out_dir / img_path.name)
            cropped_count += 1
            stats["body_cropped"] += 1

        if cropped_count > 0:
            stats["pets_with_crops"] += 1

        details.append({
            "pet_id": pet_id,
            "total_images": len(images),
            "body_crops": cropped_count,
        })

        if pet_idx % 50 == 0 or pet_idx == len(pet_dirs):
            elapsed = time.time() - t_start
            print(
                f"  [{pet_idx}/{len(pet_dirs)}] "
                f"body_cropped={stats['body_cropped']} "
                f"no_det={stats['no_detection']} "
                f"elapsed={elapsed:.1f}s"
            )

    elapsed = time.time() - t_start
    print(f"\n{'='*50}")
    print(f"Body Crop Extraction Complete")
    print(f"{'='*50}")
    print(f"  Pets with body crops: {stats['pets_with_crops']}")
    print(f"  Total images:         {stats['total_images']}")
    print(f"  Body crops:           {stats['body_cropped']}")
    print(f"  No detection:         {stats['no_detection']}")
    print(f"  Too small:            {stats['too_small']}")
    print(f"  Errors:               {stats['error']}")
    print(f"  Time:                 {elapsed:.1f}s")
    if stats["total_images"] > 0:
        rate = stats["body_cropped"] / stats["total_images"] * 100
        print(f"  Extraction rate:      {rate:.1f}%")

    report_path = output_root / "extraction_report.json"
    report_path.write_text(
        json.dumps(
            {"stats": stats, "details": details, "args": vars(args)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
