# Phase 2: Body Recognition Module Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** Add whole-body pet recognition as a fallback/complement to face recognition, so the platform can identify pets even when only body photos are available.

**Architecture:** Dual-channel pipeline — YOLOv8 body detection → ResNet-18 body embedding → Milvus body gallery search. Face recognition remains primary; body recognition activates when face detection fails or as supplementary signal.

**Tech Stack:** YOLOv8 (ultralytics), ResNet-18 + ArcFace (existing V2 architecture), Milvus (separate collection), FastAPI

---

## Context

### Current State (Phase 1)
- Face detector: Faster R-CNN (472MB, trained on Oxford-IIIT Pet)
- Face recognizer: ResNet-18 V2 (135MB, 433 classes, 94% acc, 509 gallery)
- Pipeline: face detect → crop → embed → Milvus search
- Stack: nginx(28200) + backend(28100) + ai(28101) + mysql + redis + minio + milvus

### What Phase 2 Adds
- Body detector: YOLOv8n (pretrained COCO, cat=15, dog=16)
- Body recognizer: ResNet-18 + ArcFace (trained on whole-body crops)
- Body gallery: Separate Milvus collection `petface_body_gallery`
- Dual-channel search: face → body → merge results
- API: `/search_body` endpoint, `/extract_body` endpoint

### Key Files Reference
- `infer_with_detector.py` — current face pipeline (509 lines)
- `build_gallery.py` — gallery backends (Json/Milvus, 343 lines)
- `api/ai_service.py` — AI FastAPI service (206 lines)
- `api/backend_service.py` — business backend (391 lines)
- `api/database.py` — SQLAlchemy models (134 lines)
- `configs/config.py` — central config (144 lines)
- `phase1_body_verify.py` — existing body detection verification (341 lines)

---

## Task 1: YOLOv8 Body Detector Integration

**Objective:** Add YOLOv8-based whole-body pet detection as `PetBodyDetector` class in `infer_with_detector.py`

**Files:**
- Modify: `infer_with_detector.py` (add after `CatFaceDetector` class, ~line 145)
- Modify: `configs/config.py` (add body detection config)

**Step 1: Add body detection config to `configs/config.py`**

Add after line 50 (`NUM_CLASSES`):

```python
# Body detection (YOLOv8)
BODY_DET_CONF = float(os.getenv("PETFACE_BODY_DET_CONF", "0.3"))
BODY_DET_MODEL = os.getenv("PETFACE_BODY_DET_MODEL", "yolov8n.pt")
BODY_IMG_SIZE = int(os.getenv("PETFACE_BODY_IMG_SIZE", "224"))
BODY_EMBEDDING_SIZE = int(os.getenv("PETFACE_BODY_EMBEDDING_SIZE", "512"))
BODY_RECOGNIZER_CKPT = Path(
    os.getenv(
        "PETFACE_BODY_RECOGNIZER_CKPT",
        str(CHECKPOINT_DIR / "petface_body_training" / "best_model.pth"),
    )
)
BODY_GALLERY_PATH = Path(
    os.getenv(
        "PETFACE_BODY_GALLERY_JSON",
        str(CHECKPOINT_DIR / "petface_body_training" / "gallery.json"),
    )
)
MILVUS_BODY_COLLECTION = os.getenv("PETFACE_MILVUS_BODY_COLLECTION", "petface_body_gallery")
```

**Step 2: Add `PetBodyDetector` class to `infer_with_detector.py`**

Add after the `CatFaceDetector` class (after line 144):

```python
class PetBodyDetector:
    """YOLOv8-based detector for whole-body pets."""

    # COCO class IDs for pets
    PET_CLASSES = {15: "cat", 16: "dog"}

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        device: str | None = None,
        conf_threshold: float = 0.3,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics is required for body detection. "
                "Install with: pip install ultralytics"
            )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.conf_threshold = conf_threshold
        self.model = YOLO(model_name)
        print(f"[INFO] Loaded YOLOv8 body detector: {model_name}")

    @torch.no_grad()
    def detect(self, image: Image.Image) -> list[dict[str, Any]]:
        """Detect whole-body pets. Returns list of {box, score, label, class_id}."""
        preds = self.model(image, verbose=False, conf=self.conf_threshold, device=self.device)
        results: list[dict[str, Any]] = []
        for box in preds[0].boxes:
            cls_id = int(box.cls[0])
            if cls_id not in self.PET_CLASSES:
                continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            if x2 <= x1 or y2 <= y1:
                continue
            results.append({
                "box": [x1, y1, x2, y2],
                "score": round(conf, 4),
                "label": self.PET_CLASSES[cls_id],
                "class_id": cls_id,
            })
        results.sort(key=lambda item: item["score"], reverse=True)
        return results
```

**Step 3: Add `load_body_detector` factory function**

Add after `load_detector` function (~line 287):

```python
def load_body_detector(
    model_name: str = "yolov8n.pt",
    device: str | None = None,
    conf_threshold: float = 0.3,
) -> PetBodyDetector:
    return PetBodyDetector(model_name=model_name, device=device, conf_threshold=conf_threshold)
```

**Step 4: Verify import works**

```bash
cd /mnt/c/Users/lyf/Desktop/寻宠平台/pet_face_rec
python -c "from infer_with_detector import PetBodyDetector; print('OK')"
```

**Step 5: Commit**

```bash
git add infer_with_detector.py configs/config.py
git commit -m "feat: add YOLOv8 body detector (PetBodyDetector)"
```

---

## Task 2: Body Crop Extraction Script

**Objective:** Create `extract_body_crops.py` to process cat-individuals dataset through YOLOv8, extracting whole-body crops for training.

**Files:**
- Create: `extract_body_crops.py`

**Step 1: Create the script**

```python
"""Extract whole-body pet crops from a dataset using YOLOv8.

Usage:
    python extract_body_crops.py --input /path/to/cat-individuals --output /path/to/body_crops

For Kaggle:
    python extract_body_crops.py --input /kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset --output /kaggle/working/body_crops
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Extract body crops using YOLOv8")
    parser.add_argument("--input", required=True, help="Root of identity dataset (subdirs per pet)")
    parser.add_argument("--output", required=True, help="Output directory for body crops")
    parser.add_argument("--conf", type=float, default=0.3, help="YOLOv8 confidence threshold")
    parser.add_argument("--padding", type=float, default=0.08, help="Padding ratio around bbox")
    parser.add_argument("--min_size", type=int, default=50, help="Minimum crop size in pixels")
    args = parser.parse_args()

    input_root = Path(args.input)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: pip install ultralytics")
        return

    print(f"Loading YOLOv8n...")
    model = YOLO("yolov8n.pt")

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    pet_dirs = sorted([d for d in input_root.iterdir() if d.is_dir()])
    print(f"Found {len(pet_dirs)} pet directories")

    stats = {"total_images": 0, "body_cropped": 0, "no_detection": 0, "too_small": 0, "pets": 0}
    report: list[dict] = []

    for pet_dir in pet_dirs:
        pet_id = pet_dir.name
        out_dir = output_root / pet_id
        out_dir.mkdir(parents=True, exist_ok=True)

        images = sorted([f for f in pet_dir.iterdir() if f.suffix.lower() in img_exts])
        cropped_count = 0

        for img_path in images:
            stats["total_images"] += 1
            try:
                image = Image.open(img_path).convert("RGB")
                w, h = image.size
            except Exception:
                continue

            preds = model(image, verbose=False, conf=args.conf)
            best_box = None
            best_conf = 0.0

            for box in preds[0].boxes:
                cls_id = int(box.cls[0])
                if cls_id not in (15, 16):  # cat, dog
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
            stats["pets"] += 1
        report.append({"pet_id": pet_id, "total": len(images), "cropped": cropped_count})

    print(f"\nResults:")
    print(f"  Pets with body crops: {stats['pets']}")
    print(f"  Total images processed: {stats['total_images']}")
    print(f"  Body crops extracted: {stats['body_cropped']}")
    print(f"  No detection: {stats['no_detection']}")
    print(f"  Too small: {stats['too_small']}")

    report_path = output_root / "extraction_report.json"
    report_path.write_text(json.dumps({"stats": stats, "details": report}, indent=2))
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
```

**Step 2: Verify syntax**

```bash
python -m compileall extract_body_crops.py
```

**Step 3: Commit**

```bash
git add extract_body_crops.py
git commit -m "feat: add body crop extraction script for YOLOv8"
```

---

## Task 3: Kaggle Body Recognition Training Script

**Objective:** Create standalone Kaggle training script for body recognition model, parallel to `kaggle_singlefile_cat_individual_final.py`.

**Files:**
- Create: `kaggle_body_recognition.py`

**Step 1: Create the script**

Key differences from face training:
- Uses YOLOv8 body crops instead of face crops
- Same ResNet-18 + ArcFace architecture (reuse from face V2)
- Two-stage training: Stage A (warmup, frozen backbone) → Stage B (full finetune)
- Output: `body_best_model.pth`, `body_gallery.json`, `body_training_history.json`

The script structure mirrors `kaggle_singlefile_cat_individual_final.py` but:
1. First runs YOLOv8 body crop extraction on the cat-individuals dataset
2. Then trains ResNet-18 + ArcFace on the body crops
3. Exports body gallery

Full script will be ~600 lines (same pattern as the face training script).

**Step 2: Verify syntax**

```bash
python -m compileall kaggle_body_recognition.py
```

**Step 3: Commit**

```bash
git add kaggle_body_recognition.py
git commit -m "feat: add Kaggle body recognition training script"
```

---

## Task 4: Body Gallery Backend

**Objective:** Extend `build_gallery.py` to support body gallery as a separate Milvus collection.

**Files:**
- Modify: `build_gallery.py` (add `MilvusBodyGalleryBackend` or parameterize collection name)
- Modify: `configs/config.py` (already done in Task 1)

**Step 1: Parameterize `MilvusGalleryBackend` collection name**

The current `MilvusGalleryBackend.__init__` already accepts `collection_name`. We just need a factory function:

Add to `build_gallery.py` after `create_gallery_backend` (~line 324):

```python
def create_body_gallery_backend(
    preferred_backend: str | None = None,
    fallback_to_json: bool = USE_JSON_GALLERY_FALLBACK,
    json_path: str | Path = BODY_GALLERY_PATH,
) -> GalleryBackend:
    from configs.config import MILVUS_BODY_COLLECTION
    preferred = (preferred_backend or GALLERY_BACKEND).lower()
    if preferred == "milvus":
        try:
            return MilvusGalleryBackend(collection_name=MILVUS_BODY_COLLECTION)
        except Exception:
            if not fallback_to_json:
                raise
    return JsonGalleryBackend(json_path)
```

Also add `BODY_GALLERY_PATH` and `MILVUS_BODY_COLLECTION` imports at top of `build_gallery.py`.

**Step 2: Verify**

```bash
python -c "from build_gallery import create_body_gallery_backend; print('OK')"
```

**Step 3: Commit**

```bash
git add build_gallery.py
git commit -m "feat: add body gallery backend factory"
```

---

## Task 5: Dual-Channel Search Pipeline

**Objective:** Create `detect_and_recognize_dual` function that tries face first, falls back to body, merges results.

**Files:**
- Modify: `infer_with_detector.py` (add dual-channel function)

**Step 1: Add dual-channel function**

Add after `detect_and_recognize` (~line 352):

```python
def detect_and_recognize_dual(
    image: Image.Image,
    face_detector: CatFaceDetector,
    face_recognizer: PetFaceRecognizer,
    body_detector: PetBodyDetector,
    body_recognizer: PetFaceRecognizer,
    top_k: int = 5,
    species: str = DEFAULT_SPECIES,
) -> dict[str, Any]:
    """Dual-channel recognition: face primary, body fallback."""
    start = time.time()
    result = {"face": None, "body": None, "merged": [], "channel_used": "none"}

    # Channel 1: Face detection + recognition
    face_detections = face_detector.detect(image)
    if face_detections:
        payload = []
        for index, det in enumerate(face_detections, start=1):
            x1, y1, x2, y2 = _expand_box(det["box"], *image.size)
            face_crop = image.crop((x1, y1, x2, y2)).resize((IMG_SIZE, IMG_SIZE))
            embedding = face_recognizer.extract_from_pil(face_crop)
            candidates = face_recognizer.search(embedding, top_k=top_k, species=species)
            best = candidates[0] if candidates else None
            similarity = best["similarity"] if best else 0.0
            payload.append({
                "idx": index, "box": det["box"], "det_score": det["score"],
                "pet_id": best["pet_id"] if best and similarity >= MANUAL_REVIEW_THRESHOLD else "Unknown",
                "similarity": similarity,
                "confidence": best["confidence"] if best else "low",
                "candidates": candidates,
                "channel": "face",
            })
        result["face"] = payload
        result["channel_used"] = "face"

    # Channel 2: Body detection + recognition (always run, or only if face failed)
    body_detections = body_detector.detect(image)
    if body_detections:
        payload = []
        for index, det in enumerate(body_detections, start=1):
            x1, y1, x2, y2 = _expand_box(det["box"], *image.size)
            body_crop = image.crop((x1, y1, x2, y2)).resize((224, 224))
            embedding = body_recognizer.extract_from_pil(body_crop)
            candidates = body_recognizer.search(embedding, top_k=top_k, species=species)
            best = candidates[0] if candidates else None
            similarity = best["similarity"] if best else 0.0
            payload.append({
                "idx": index, "box": det["box"], "det_score": det["score"],
                "pet_id": best["pet_id"] if best and similarity >= MANUAL_REVIEW_THRESHOLD else "Unknown",
                "similarity": similarity,
                "confidence": best["confidence"] if best else "low",
                "candidates": candidates,
                "channel": "body",
            })
        result["body"] = payload
        if not face_detections:
            result["channel_used"] = "body"

    # Merge: deduplicate by pet_id, keep highest similarity across channels
    all_candidates: dict[str, dict] = {}
    for channel_key in ("face", "body"):
        for det in (result[channel_key] or []):
            for cand in det.get("candidates", []):
                pid = cand["pet_id"]
                existing = all_candidates.get(pid)
                if existing is None or cand["similarity"] > existing["similarity"]:
                    all_candidates[pid] = {**cand, "source_channel": channel_key}

    result["merged"] = sorted(all_candidates.values(), key=lambda x: x["similarity"], reverse=True)[:top_k]
    result["elapsed_ms"] = round((time.time() - start) * 1000, 1)
    return result
```

**Step 2: Commit**

```bash
git add infer_with_detector.py
git commit -m "feat: add dual-channel (face+body) recognition pipeline"
```

---

## Task 6: AI Service Body Endpoints

**Objective:** Add `/search_body`, `/extract_body`, `/health_body` endpoints to the AI service.

**Files:**
- Modify: `api/ai_service.py`

**Step 1: Add body detector/recognizer to lifespan**

In `ai_service.py` lifespan function, add body model loading:

```python
# In lifespan(), after face recognizer loading:
from infer_with_detector import load_body_detector, PetBodyRecognizer
body_detector = load_body_detector()
# body_recognizer will be loaded when checkpoint exists
body_recognizer = None
body_ckpt = Path(os.getenv("PETFACE_BODY_RECOGNIZER_CKPT", "checkpoints/petface_body_training/best_model.pth"))
if body_ckpt.exists():
    body_recognizer = PetBodyRecognizer(ckpt_path=body_ckpt)
STATE["body_detector"] = body_detector
STATE["body_recognizer"] = body_recognizer
```

**Step 2: Add `/search_body` endpoint**

```python
@app.post("/search_body")
async def search_body(file: UploadFile = File(...), top_k: int = 5):
    body_rec = STATE.get("body_recognizer")
    body_det = STATE.get("body_detector")
    if not body_rec or not body_det:
        raise HTTPException(503, "Body recognition not available")
    image = _read_image(await file.read())
    # ... detect body, extract embedding, search body gallery
```

**Step 3: Add `/search_dual` endpoint**

Combines face + body results.

**Step 4: Commit**

```bash
git add api/ai_service.py
git commit -m "feat: add body and dual-channel search API endpoints"
```

---

## Task 7: Backend Integration

**Objective:** Update backend service to use dual-channel search when processing clues.

**Files:**
- Modify: `api/backend_service.py` (update `_run_clue_ai_search`)
- Modify: `api/database.py` (add `body_embedding_json` to Pet model)

**Step 1: Update Pet model**

Add `body_embedding_json` and `body_gallery_status` fields to `Pet` class.

**Step 2: Update clue search to use dual-channel**

Change `_run_clue_ai_search` to call `/search_dual` instead of `/search`.

**Step 3: Update pet registration to also extract body embedding**

Call `/extract_body` in addition to `/extract` during registration.

**Step 4: Commit**

---

## Task 8: Kaggle Training Execution

**Objective:** Run the body recognition training on Kaggle and promote the checkpoint.

**Steps:**
1. Copy `kaggle_body_recognition.py` to a Kaggle notebook
2. Attach `timost1234/cat-individuals` dataset
3. Run on T4/P100 GPU
4. Download `body_best_model.pth` + `body_gallery.json`
5. Place in `checkpoints/petface_body_training/`
6. Restart AI service

**Verification:**
```bash
curl http://localhost:28101/health
# Should show body_recognizer_loaded: true
```

---

## Task 9: End-to-End Verification

**Objective:** Verify the complete dual-channel pipeline works.

**Tests:**
1. Face-only image → should use face channel
2. Body-only image (side/back view) → should use body channel
3. Both face and body visible → should merge results
4. No pet detected → should return empty
5. Gallery registration with both embeddings

**Commands:**
```bash
# Test face detection
curl -X POST http://localhost:28101/search -F "file=@test_cat_face.jpg"

# Test body detection
curl -X POST http://localhost:28101/search_body -F "file=@test_cat_body.jpg"

# Test dual channel
curl -X POST http://localhost:28101/search_dual -F "file=@test_cat_full.jpg"
```

---

## Execution Order

```
Task 1 (YOLOv8 detector)     ← foundation
Task 2 (crop extraction)     ← needs Task 1
Task 3 (training script)     ← needs Task 2
Task 4 (body gallery)        ← parallel with Task 2-3
Task 5 (dual pipeline)       ← needs Task 1 + 4
Task 6 (API endpoints)       ← needs Task 5
Task 7 (backend integration) ← needs Task 6
Task 8 (Kaggle training)     ← needs Task 3, can start anytime
Task 9 (E2E verification)    ← needs all above
```

## Risk Mitigation

1. **YOLOv8 not installed in Docker AI image**: Add `ultralytics` to `Dockerfile.ai` pip install
2. **Body model accuracy**: Start with pretrained ResNet-18 + ArcFace, same as face V2 which achieved 94%
3. **Milvus collection conflicts**: Use separate collection name `petface_body_gallery`
4. **Inference latency**: YOLOv8n is lightweight (~6ms), body crop + embed adds ~20ms per detection
5. **Kaggle GPU availability**: Script supports auto-resume, can run on T4 or P100
