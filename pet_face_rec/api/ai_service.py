"""AI inference service for quality checks, embedding extraction, and search."""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from build_gallery import aggregate_embeddings, register_pet_by_vector
from configs.config import (
    BODY_DET_CONF,
    BODY_DET_MODEL,
    BODY_RECOGNIZER_CKPT,
    DETECTOR_CKPT,
    RECOGNIZER_CKPT,
)
from infer_with_detector import (
    detect_and_recognize,
    detect_and_recognize_dual,
    extract_feature_from_pil,
    load_body_detector,
    load_body_recognizer,
    load_detector,
    load_recognizer,
)
from quality_check import check_image_quality

logger = logging.getLogger("petface.ai")

STATE: dict[str, Any] = {}


def _read_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def _aggregate_search_candidates(
    detections: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    best_by_pet: dict[str, dict[str, Any]] = {}
    for detection in detections:
        detection_idx = detection.get("idx")
        box = detection.get("box")
        det_score = detection.get("det_score")
        for candidate in detection.get("candidates", []):
            if candidate.get("confidence") == "low":
                continue
            pet_id = candidate.get("pet_id")
            if not pet_id:
                continue

            enriched = {
                **candidate,
                "detection_idx": detection_idx,
                "box": box,
                "det_score": det_score,
            }
            existing = best_by_pet.get(pet_id)
            if existing is None or float(enriched.get("similarity", 0.0)) > float(
                existing.get("similarity", 0.0)
            ):
                best_by_pet[pet_id] = enriched

    ranked = sorted(
        best_by_pet.values(),
        key=lambda item: float(item.get("similarity", 0.0)),
        reverse=True,
    )
    return ranked[:top_k] if top_k > 0 else ranked


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Face models (required)
    detector = load_detector(model_path=DETECTOR_CKPT)
    recognizer = load_recognizer(ckpt_path=RECOGNIZER_CKPT)
    STATE.update(
        {
            "detector": detector,
            "recognizer": recognizer,
            "gallery": recognizer.gallery,
        }
    )

    # Body models (optional — loaded if checkpoint exists)
    try:
        body_detector = load_body_detector(
            model_name=BODY_DET_MODEL, conf_threshold=BODY_DET_CONF
        )
        STATE["body_detector"] = body_detector
        logger.info("Body detector loaded: %s", BODY_DET_MODEL)
    except Exception as exc:
        logger.warning("Body detector failed to load: %s", exc)
        STATE["body_detector"] = None

    body_ckpt = Path(BODY_RECOGNIZER_CKPT)
    if body_ckpt.exists():
        try:
            body_recognizer = load_body_recognizer(ckpt_path=body_ckpt)
            STATE["body_recognizer"] = body_recognizer
            STATE["body_gallery"] = body_recognizer.gallery
            logger.info("Body recognizer loaded: %s", body_ckpt)
        except Exception as exc:
            logger.warning("Body recognizer failed to load: %s", exc)
            STATE["body_recognizer"] = None
            STATE["body_gallery"] = None
    else:
        STATE["body_recognizer"] = None
        STATE["body_gallery"] = None
        logger.info("Body recognizer checkpoint not found: %s (body channel disabled)", body_ckpt)

    yield
    STATE.clear()


app = FastAPI(title="PetFace AI Service", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GalleryRegistrationRequest(BaseModel):
    pet_id: str
    embedding: list[float]
    species: str = "cat"
    metadata: dict[str, Any] = Field(default_factory=dict)


@app.post("/quality_check")
async def api_quality_check(file: UploadFile = File(...)):
    image = _read_image(await file.read())
    return check_image_quality(image)


@app.post("/extract")
async def api_extract(files: list[UploadFile] = File(...)):
    features = []
    errors = []
    qualities = []
    for upload in files:
        raw = await upload.read()
        image = _read_image(raw)
        quality = check_image_quality(image)
        qualities.append({"filename": upload.filename, "quality": quality})
        if not quality["is_valid"]:
            errors.append(
                {
                    "filename": upload.filename,
                    "reason": quality["suggestions"],
                }
            )
            continue

        embedding = extract_feature_from_pil(
            STATE["detector"],
            STATE["recognizer"],
            image,
        )
        if embedding is None:
            errors.append(
                {
                    "filename": upload.filename,
                    "reason": ["No clear cat face detected."],
                }
            )
            continue
        features.append(embedding)

    if not features:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "All images failed quality validation or cat-face detection.",
                "errors": errors,
            },
        )

    averaged = aggregate_embeddings(features)
    return {
        "embedding": averaged.tolist(),
        "valid_count": len(features),
        "errors": errors,
        "qualities": qualities,
    }


@app.post("/search")
async def api_search(file: UploadFile = File(...), top_k: int = 5):
    image = _read_image(await file.read())
    quality = check_image_quality(image)
    if not quality["is_valid"]:
        return {
            "status": "quality_rejected",
            "quality": quality,
            "candidates": [],
            "detections": [],
        }

    result = detect_and_recognize(
        image=image,
        detector=STATE["detector"],
        recognizer=STATE["recognizer"],
        top_k=top_k,
    )
    candidates = _aggregate_search_candidates(result["detections"], top_k=top_k)

    return {
        "status": "ok",
        "quality": quality,
        "candidates": candidates,
        "detections": result["detections"],
        "elapsed_ms": result["elapsed_ms"],
    }


@app.post("/register_gallery")
async def api_register_gallery(request: GalleryRegistrationRequest):
    register_pet_by_vector(
        STATE["gallery"],
        pet_id=request.pet_id,
        embedding=request.embedding,
        species=request.species,
        metadata=request.metadata,
    )
    return {"status": "ok", "pet_id": request.pet_id}


@app.post("/extract_body")
async def api_extract_body(files: list[UploadFile] = File(...)):
    """Extract body embeddings from uploaded images using YOLOv8 body detection."""
    body_recognizer = STATE.get("body_recognizer")
    body_detector = STATE.get("body_detector")
    if not body_recognizer or not body_detector:
        raise HTTPException(503, "Body recognition not available (model not loaded).")

    features = []
    errors = []
    for upload in files:
        raw = await upload.read()
        image = _read_image(raw)

        detections = body_detector.detect(image)
        if not detections:
            errors.append({"filename": upload.filename, "reason": ["No pet body detected."]})
            continue

        # Use the best detection
        best = detections[0]
        x1, y1, x2, y2 = best["box"]
        w, h = image.size
        pad_x = int((x2 - x1) * 0.08)
        pad_y = int((y2 - y1) * 0.08)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)
        body_crop = image.crop((x1, y1, x2, y2))

        embedding = body_recognizer.extract_from_pil(body_crop)
        features.append(embedding)

    if not features:
        raise HTTPException(
            status_code=400,
            detail={"message": "No pet body detected in any image.", "errors": errors},
        )

    averaged = aggregate_embeddings(features)
    return {
        "embedding": averaged.tolist(),
        "valid_count": len(features),
        "errors": errors,
    }


@app.post("/search_body")
async def api_search_body(file: UploadFile = File(...), top_k: int = 5):
    """Search using body recognition only."""
    body_recognizer = STATE.get("body_recognizer")
    body_detector = STATE.get("body_detector")
    if not body_recognizer or not body_detector:
        raise HTTPException(503, "Body recognition not available.")

    image = _read_image(await file.read())
    detections = body_detector.detect(image)
    if not detections:
        return {"status": "no_detection", "candidates": [], "detections": []}

    best = detections[0]
    x1, y1, x2, y2 = best["box"]
    w, h = image.size
    pad_x = int((x2 - x1) * 0.08)
    pad_y = int((y2 - y1) * 0.08)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)
    body_crop = image.crop((x1, y1, x2, y2))

    import time
    t0 = time.time()
    embedding = body_recognizer.extract_from_pil(body_crop)
    candidates = body_recognizer.search(embedding, top_k=top_k)
    elapsed_ms = round((time.time() - t0) * 1000, 1)

    return {
        "status": "ok",
        "candidates": candidates,
        "detections": [{"box": best["box"], "score": best["score"], "label": best.get("label", "")}],
        "elapsed_ms": elapsed_ms,
    }


@app.post("/search_dual")
async def api_search_dual(file: UploadFile = File(...), top_k: int = 5):
    """Search using dual-channel (face + body) recognition."""
    image = _read_image(await file.read())

    quality = check_image_quality(image)
    if not quality["is_valid"]:
        return {
            "status": "quality_rejected",
            "quality": quality,
            "candidates": [],
        }

    result = detect_and_recognize_dual(
        image=image,
        face_detector=STATE["detector"],
        face_recognizer=STATE["recognizer"],
        body_detector=STATE.get("body_detector"),
        body_recognizer=STATE.get("body_recognizer"),
        top_k=top_k,
    )

    return {
        "status": "ok",
        "quality": quality,
        "candidates": result["merged"],
        "face_detections": result["face"],
        "body_detections": result["body"],
        "channel_used": result["channel_used"],
        "elapsed_ms": result["elapsed_ms"],
    }


@app.post("/register_body_gallery")
async def api_register_body_gallery(request: GalleryRegistrationRequest):
    """Register a body embedding in the body gallery."""
    body_gallery = STATE.get("body_gallery")
    if not body_gallery:
        raise HTTPException(503, "Body gallery not available.")
    register_pet_by_vector(
        body_gallery,
        pet_id=request.pet_id,
        embedding=request.embedding,
        species=request.species,
        metadata=request.metadata,
    )
    return {"status": "ok", "pet_id": request.pet_id, "gallery": "body"}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "detector_loaded": "detector" in STATE,
        "recognizer_loaded": "recognizer" in STATE,
        "gallery_backend": type(STATE.get("gallery")).__name__,
        "body_detector_loaded": STATE.get("body_detector") is not None,
        "body_recognizer_loaded": STATE.get("body_recognizer") is not None,
        "body_gallery_backend": type(STATE.get("body_gallery")).__name__
        if STATE.get("body_gallery")
        else "none",
    }
