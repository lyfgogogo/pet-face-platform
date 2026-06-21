"""Phase 1: Whole-body recognition verification script.

Tests:
1. YOLOv8 whole-body pet detection
2. ResNet-50 body feature extraction
3. Face vs body embedding comparison
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms, models


# ── Config ──────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent / "data" / "petface_cat"
OUTPUT_DIR = Path(__file__).parent / "results" / "phase1_body_verification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_DIM = 512
IMG_SIZE_BODY = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Step 1: YOLOv8 Whole-Body Detection ────────────────────────────────

def test_yolo_detection():
    """Test YOLOv8 for whole-body pet detection."""
    print("\n" + "=" * 60)
    print("Step 1: YOLOv8 Whole-Body Detection")
    print("=" * 60)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("  ERROR: ultralytics not installed. Run: pip install ultralytics")
        return None

    # Load pretrained YOLOv8-nano (COCO classes: cat=15, dog=16)
    print("  Loading YOLOv8n (pretrained on COCO)...")
    model = YOLO("yolov8n.pt")

    # Find test images
    test_images = []
    for breed_dir in sorted(DATA_DIR.iterdir()):
        if not breed_dir.is_dir():
            continue
        imgs = sorted(breed_dir.glob("*.jpg"))[:3]
        test_images.extend(imgs)
        if len(test_images) >= 10:
            break

    if not test_images:
        print("  ERROR: No test images found in", DATA_DIR)
        return None

    print(f"  Testing on {len(test_images)} images...")

    results_summary = {
        "total_images": len(test_images),
        "cat_detected": 0,
        "dog_detected": 0,
        "no_detection": 0,
        "detections": [],
    }

    for img_path in test_images:
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        # Run YOLOv8 inference
        t0 = time.time()
        preds = model(image, verbose=False, conf=0.3)
        elapsed_ms = (time.time() - t0) * 1000

        detections = []
        for box in preds[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if cls in [15, 16]:  # cat=15, dog=16
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                label = "cat" if cls == 15 else "dog"
                detections.append({
                    "label": label,
                    "confidence": round(conf, 3),
                    "box": [int(x1), int(y1), int(x2), int(y2)],
                })
                if label == "cat":
                    results_summary["cat_detected"] += 1
                else:
                    results_summary["dog_detected"] += 1

        if not detections:
            results_summary["no_detection"] += 1

        results_summary["detections"].append({
            "file": str(img_path.name),
            "size": f"{w}x{h}",
            "elapsed_ms": round(elapsed_ms, 1),
            "detections": detections,
        })

    # Print summary
    print(f"\n  Results:")
    print(f"    Total images:  {results_summary['total_images']}")
    print(f"    Cat detected:  {results_summary['cat_detected']}")
    print(f"    Dog detected:  {results_summary['dog_detected']}")
    print(f"    No detection:  {results_summary['no_detection']}")
    print(f"    Detection rate: {(results_summary['cat_detected'] + results_summary['dog_detected']) / results_summary['total_images'] * 100:.1f}%")

    # Show sample detections
    print(f"\n  Sample detections:")
    for det in results_summary["detections"][:5]:
        boxes = det["detections"]
        if boxes:
            b = boxes[0]
            print(f"    {det['file']}: {b['label']} ({b['confidence']:.2f}) box={b['box']} [{det['elapsed_ms']:.0f}ms]")
        else:
            print(f"    {det['file']}: NO DETECTION [{det['elapsed_ms']:.0f}ms]")

    return results_summary


# ── Step 2: ResNet-50 Body Feature Extraction ──────────────────────────

class PetBodyNet(nn.Module):
    """ResNet-50 based body feature extractor."""

    def __init__(self, embedding_dim: int = EMBEDDING_DIM):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # Remove FC
        self.embedding = nn.Sequential(
            nn.Linear(2048, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).flatten(1)
        x = self.embedding(x)
        return F.normalize(x, p=2, dim=1)


def get_body_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE_BODY, IMG_SIZE_BODY)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def test_body_feature_extraction():
    """Test ResNet-50 body feature extraction."""
    print("\n" + "=" * 60)
    print("Step 2: ResNet-50 Body Feature Extraction")
    print("=" * 60)

    print(f"  Device: {DEVICE}")
    print("  Loading pretrained ResNet-50 body network...")
    model = PetBodyNet(embedding_dim=EMBEDDING_DIM).to(DEVICE).eval()
    transform = get_body_transform()

    # Test on a few images
    test_images = []
    for breed_dir in sorted(DATA_DIR.iterdir()):
        if not breed_dir.is_dir():
            continue
        imgs = sorted(breed_dir.glob("*.jpg"))[:2]
        test_images.extend(imgs)
        if len(test_images) >= 6:
            break

    print(f"  Extracting features from {len(test_images)} images...")

    embeddings = []
    for img_path in test_images:
        image = Image.open(img_path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            emb = model(tensor).squeeze(0).cpu().numpy()

        embeddings.append({
            "file": img_path.name,
            "breed": img_path.parent.name,
            "embedding": emb,
            "norm": float(np.linalg.norm(emb)),
        })

    # Check embedding quality
    print(f"\n  Embedding stats:")
    for e in embeddings:
        print(f"    {e['file']:30s} breed={e['breed']:15s} norm={e['norm']:.4f}")

    # Compute pairwise cosine similarities
    print(f"\n  Pairwise cosine similarities:")
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sim = np.dot(embeddings[i]["embedding"], embeddings[j]["embedding"])
            same_breed = embeddings[i]["breed"] == embeddings[j]["breed"]
            marker = "SAME BREED" if same_breed else "diff breed"
            print(f"    {embeddings[i]['file'][:20]:20s} vs {embeddings[j]['file'][:20]:20s}: {sim:.4f} ({marker})")

    return embeddings


# ── Step 3: Face vs Body Comparison ────────────────────────────────────

def test_face_vs_body():
    """Compare face detection vs body detection on the same images."""
    print("\n" + "=" * 60)
    print("Step 3: Face vs Body Detection Comparison")
    print("=" * 60)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("  SKIP: ultralytics not installed")
        return

    # Load face detector (existing)
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        from infer_with_detector import CatFaceDetector
        face_detector = CatFaceDetector()
        has_face_detector = True
        print("  Face detector: Loaded (Faster R-CNN)")
    except Exception as e:
        has_face_detector = False
        print(f"  Face detector: NOT AVAILABLE ({e})")

    # Load body detector (YOLOv8)
    body_detector = YOLO("yolov8n.pt")
    print("  Body detector: Loaded (YOLOv8n)")

    # Test images
    test_images = []
    for breed_dir in sorted(DATA_DIR.iterdir()):
        if not breed_dir.is_dir():
            continue
        imgs = sorted(breed_dir.glob("*.jpg"))[:2]
        test_images.extend(imgs)
        if len(test_images) >= 8:
            break

    print(f"\n  Comparing on {len(test_images)} images:")
    print(f"  {'Image':30s} {'Face Det':>10s} {'Body Det':>10s} {'Notes':20s}")
    print("  " + "-" * 75)

    face_found = 0
    body_found = 0
    both_found = 0
    only_body = 0

    for img_path in test_images:
        image = Image.open(img_path).convert("RGB")
        fname = img_path.name

        # Face detection
        face_ok = False
        if has_face_detector:
            try:
                faces = face_detector.detect(image)
                face_ok = len(faces) > 0
            except Exception:
                pass

        # Body detection (YOLOv8, cat/dog classes)
        preds = body_detector(image, verbose=False, conf=0.3)
        body_ok = False
        for box in preds[0].boxes:
            if int(box.cls[0]) in [15, 16]:
                body_ok = True
                break

        if face_ok:
            face_found += 1
        if body_ok:
            body_found += 1
        if face_ok and body_ok:
            both_found += 1
        if body_ok and not face_ok:
            only_body += 1

        notes = []
        if body_ok and not face_ok:
            notes.append("BODY ONLY - face missed!")
        elif face_ok and body_ok:
            notes.append("both detected")
        elif not face_ok and not body_ok:
            notes.append("neither detected")

        print(f"  {fname:30s} {'✅' if face_ok else '❌':>10s} {'✅' if body_ok else '❌':>10s} {', '.join(notes):20s}")

    print(f"\n  Summary:")
    print(f"    Face detected:   {face_found}/{len(test_images)} ({face_found/len(test_images)*100:.0f}%)")
    print(f"    Body detected:   {body_found}/{len(test_images)} ({body_found/len(test_images)*100:.0f}%)")
    print(f"    Both detected:   {both_found}/{len(test_images)}")
    print(f"    Body only (face missed): {only_body}/{len(test_images)}")

    if only_body > 0:
        print(f"\n  ⭐ KEY FINDING: {only_body} images had NO face but DID have body detection!")
        print(f"     This proves body detection adds value as a fallback channel.")
    else:
        print(f"\n  Note: All body-detected images also had face detection in this sample.")
        print(f"     Try with side/back view images to see body-only cases.")


# ── Main ───────────────────────────────────────────────────────────────

def main():
    print("Phase 1: Whole-Body Recognition Verification")
    print(f"Data dir: {DATA_DIR}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Device: {DEVICE}")

    # Step 1
    yolo_results = test_yolo_detection()

    # Step 2
    body_embeddings = test_body_feature_extraction()

    # Step 3
    test_face_vs_body()

    print("\n" + "=" * 60)
    print("Phase 1 Verification Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
