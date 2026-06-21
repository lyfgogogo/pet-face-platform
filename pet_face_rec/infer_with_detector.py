"""Cat-face detection + recognition pipeline for CLI use and API reuse."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from build_gallery import aggregate_embeddings, create_gallery_backend, search_similar
from configs.config import (
    AUTO_NOTIFY_THRESHOLD,
    BODY_DET_CONF,
    BODY_DET_MODEL,
    BODY_EMBEDDING_SIZE,
    BODY_IMG_SIZE,
    DEFAULT_SPECIES,
    DETECTION_CONF_THRESHOLD,
    DETECTOR_CKPT,
    EMBEDDING_SIZE,
    GALLERY_BACKEND,
    IMG_SIZE,
    MANUAL_REVIEW_THRESHOLD,
    NUM_DETECTOR_CLASSES,
    RECOGNIZER_CKPT,
)
from models.petfacenet_cbam import PetFaceNetCBAM

# ImageNet normalization for V2 model
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PetBodyNetResNet18(nn.Module):
    """ResNet-18 based body feature extractor (V2 model)."""

    def __init__(self, embedding_dim: int = 512) -> None:
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.embedding_head = nn.Sequential(
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).flatten(1)
        x = self.embedding_head(x)
        return F.normalize(x, p=2, dim=1)


def get_infer_transform(use_imagenet_norm: bool = False) -> transforms.Compose:
    size = 224 if use_imagenet_norm else IMG_SIZE
    mean = IMAGENET_MEAN if use_imagenet_norm else [0.5, 0.5, 0.5]
    std = IMAGENET_STD if use_imagenet_norm else [0.5, 0.5, 0.5]
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def _require_checkpoint(path: str | Path, component: str) -> Path:
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"{component} checkpoint not found: {checkpoint_path}"
        )
    return checkpoint_path


class CatFaceDetector:
    """Faster R-CNN detector for cat faces."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str | None = None,
        conf_threshold: float = DETECTION_CONF_THRESHOLD,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.conf_threshold = conf_threshold

        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(
            in_features, NUM_DETECTOR_CLASSES
        )

        resolved_path = _require_checkpoint(
            model_path or DETECTOR_CKPT,
            "Detector",
        )
        checkpoint = torch.load(
            resolved_path, map_location=self.device, weights_only=False
        )
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
        model.load_state_dict(state_dict, strict=False)

        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def detect(self, image: Image.Image) -> list[dict[str, Any]]:
        tensor = transforms.ToTensor()(image).to(self.device)
        output = self.model([tensor])[0]
        results: list[dict[str, Any]] = []
        for box, score, label in zip(
            output["boxes"].cpu().numpy(),
            output["scores"].cpu().numpy(),
            output["labels"].cpu().numpy(),
        ):
            if int(label) != 1 or float(score) < self.conf_threshold:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            if x2 <= x1 or y2 <= y1:
                continue
            results.append(
                {
                    "box": [x1, y1, x2, y2],
                    "score": round(float(score), 4),
                }
            )
        results.sort(key=lambda item: item["score"], reverse=True)
        return results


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
            results.append(
                {
                    "box": [x1, y1, x2, y2],
                    "score": round(conf, 4),
                    "label": self.PET_CLASSES[cls_id],
                    "class_id": cls_id,
                }
            )
        results.sort(key=lambda item: item["score"], reverse=True)
        return results


class PetFaceRecognizer:
    """Recognizer that extracts embeddings and searches the active gallery."""

    def __init__(
        self,
        ckpt_path: str | Path = RECOGNIZER_CKPT,
        device: str | None = None,
        gallery_backend: str | None = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        checkpoint_path = _require_checkpoint(ckpt_path, "Recognizer")
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )

        # Auto-detect model version from checkpoint
        model_version = ""
        if isinstance(checkpoint, dict):
            model_version = checkpoint.get("model_version", "")

        use_v2 = model_version == "resnet18_v2" or "resnet18" in model_version
        self.use_imagenet_norm = use_v2
        self.transform = get_infer_transform(use_imagenet_norm=use_v2)
        self.gallery = create_gallery_backend(preferred_backend=gallery_backend or GALLERY_BACKEND)

        if use_v2:
            self.model = PetBodyNetResNet18(embedding_dim=EMBEDDING_SIZE).to(self.device)
            print(f"[INFO] Loaded V2 ResNet-18 recognizer")
        else:
            self.model = PetFaceNetCBAM(embedding_dim=EMBEDDING_SIZE).to(self.device)
            print(f"[INFO] Loaded V1 PetFaceNetCBAM recognizer")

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
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

    @torch.no_grad()
    def extract_from_pil(self, image: Image.Image) -> np.ndarray:
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        embedding = self.model(tensor).squeeze(0).cpu().numpy()
        return embedding

    def search(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        species: str = DEFAULT_SPECIES,
    ) -> list[dict[str, Any]]:
        return search_similar(self.gallery, embedding, top_k=top_k, species=species)

    def build_gallery(
        self,
        data_dir: str | Path,
        species: str = DEFAULT_SPECIES,
        max_images_per_pet: int = 50,
    ) -> dict[str, Any]:
        root = Path(data_dir)
        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        registered = 0
        failed: list[str] = []
        for pet_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
            features: list[np.ndarray] = []
            for image_path in sorted(pet_dir.iterdir()):
                if image_path.suffix.lower() not in img_exts:
                    continue
                try:
                    image = Image.open(image_path).convert("RGB")
                    features.append(self.extract_from_pil(image))
                except Exception:
                    continue
                if len(features) >= max_images_per_pet:
                    break
            if not features:
                failed.append(pet_dir.name)
                continue
            self.gallery.upsert(
                pet_dir.name,
                aggregate_embeddings(features),
                species=species,
                metadata={"image_count": len(features)},
            )
            registered += 1

        return {
            "registered": registered,
            "failed": failed,
            "gallery_count": self.gallery.count(),
        }


def _expand_box(
    box: list[int],
    width: int,
    height: int,
    padding_ratio: float = 0.06,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    pad_x = int((x2 - x1) * padding_ratio)
    pad_y = int((y2 - y1) * padding_ratio)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def _load_font(size: int = 22) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def load_detector(
    model_path: str | Path | None = None,
    device: str | None = None,
    conf_threshold: float = DETECTION_CONF_THRESHOLD,
) -> CatFaceDetector:
    return CatFaceDetector(model_path=model_path, device=device, conf_threshold=conf_threshold)


def load_body_detector(
    model_name: str = "yolov8n.pt",
    device: str | None = None,
    conf_threshold: float = 0.3,
) -> PetBodyDetector:
    return PetBodyDetector(model_name=model_name, device=device, conf_threshold=conf_threshold)


def load_recognizer(
    ckpt_path: str | Path = RECOGNIZER_CKPT,
    device: str | None = None,
    gallery_backend: str | None = None,
) -> PetFaceRecognizer:
    return PetFaceRecognizer(
        ckpt_path=ckpt_path, device=device, gallery_backend=gallery_backend
    )


def extract_feature_from_pil(
    detector: CatFaceDetector,
    recognizer: PetFaceRecognizer,
    image: Image.Image,
) -> np.ndarray | None:
    detections = detector.detect(image)
    if not detections:
        return None
    x1, y1, x2, y2 = _expand_box(detections[0]["box"], *image.size)
    face_crop = image.crop((x1, y1, x2, y2)).resize((IMG_SIZE, IMG_SIZE))
    return recognizer.extract_from_pil(face_crop)


def detect_and_recognize(
    image: Image.Image,
    detector: CatFaceDetector,
    recognizer: PetFaceRecognizer,
    top_k: int = 5,
    species: str = DEFAULT_SPECIES,
) -> dict[str, Any]:
    start = time.time()
    detections = detector.detect(image)
    payload: list[dict[str, Any]] = []
    for index, detection in enumerate(detections, start=1):
        x1, y1, x2, y2 = _expand_box(detection["box"], *image.size)
        face_crop = image.crop((x1, y1, x2, y2)).resize((IMG_SIZE, IMG_SIZE))
        embedding = recognizer.extract_from_pil(face_crop)
        candidates = recognizer.search(embedding, top_k=top_k, species=species)
        best = candidates[0] if candidates else None
        similarity = best["similarity"] if best else 0.0
        confidence = best["confidence"] if best else "low"
        pet_id = best["pet_id"] if best and similarity >= MANUAL_REVIEW_THRESHOLD else "Unknown"

        payload.append(
            {
                "idx": index,
                "box": detection["box"],
                "det_score": detection["score"],
                "pet_id": pet_id,
                "similarity": similarity,
                "confidence": confidence,
                "need_manual_review": (
                    MANUAL_REVIEW_THRESHOLD <= similarity < AUTO_NOTIFY_THRESHOLD
                ),
                "candidates": candidates,
            }
        )

    return {
        "detections": payload,
        "elapsed_ms": round((time.time() - start) * 1000, 1),
        "total": len(payload),
        "identified": sum(1 for item in payload if item["pet_id"] != "Unknown"),
    }


class PetBodyRecognizer:
    """Body feature extractor that uses a separate body gallery for search."""

    def __init__(
        self,
        ckpt_path: str | Path,
        device: str | None = None,
        gallery_backend: str | None = None,
    ) -> None:
        from build_gallery import create_body_gallery_backend
        from configs.config import BODY_EMBEDDING_SIZE, BODY_IMG_SIZE

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.img_size = BODY_IMG_SIZE

        checkpoint_path = _require_checkpoint(ckpt_path, "Body Recognizer")
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )

        self.transform = transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

        self.model = PetBodyNetResNet18(embedding_dim=BODY_EMBEDDING_SIZE).to(
            self.device
        )

        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get("model")
                or checkpoint.get("backbone")
                or checkpoint.get("model_state_dict")
                or checkpoint.get("state_dict")
                or checkpoint
            )
        else:
            state_dict = checkpoint
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

        self.gallery = create_body_gallery_backend(
            preferred_backend=gallery_backend,
        )
        print(f"[INFO] Loaded body recognizer: {checkpoint_path}")

    @torch.no_grad()
    def extract_from_pil(self, image: Image.Image) -> np.ndarray:
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        embedding = self.model(tensor).squeeze(0).cpu().numpy()
        return embedding

    def search(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        species: str = DEFAULT_SPECIES,
    ) -> list[dict[str, Any]]:
        from build_gallery import search_similar

        return search_similar(self.gallery, embedding, top_k=top_k, species=species)


def load_body_recognizer(
    ckpt_path: str | Path,
    device: str | None = None,
    gallery_backend: str | None = None,
) -> PetBodyRecognizer:
    return PetBodyRecognizer(
        ckpt_path=ckpt_path, device=device, gallery_backend=gallery_backend
    )


def detect_and_recognize_dual(
    image: Image.Image,
    face_detector: CatFaceDetector,
    face_recognizer: PetFaceRecognizer,
    body_detector: PetBodyDetector | None = None,
    body_recognizer: PetBodyRecognizer | None = None,
    top_k: int = 5,
    species: str = DEFAULT_SPECIES,
) -> dict[str, Any]:
    """Dual-channel recognition: face primary, body fallback.

    Always runs face detection. If face detection finds results, uses face channel.
    Also runs body detection. If face found nothing but body did, uses body channel.
    When both have results, merges candidates across channels (dedup by pet_id).
    """
    start = time.time()
    result: dict[str, Any] = {
        "face": [],
        "body": [],
        "merged": [],
        "channel_used": "none",
    }

    # ── Channel 1: Face detection + recognition ──
    face_detections = face_detector.detect(image)
    if face_detections:
        payload: list[dict[str, Any]] = []
        for index, det in enumerate(face_detections, start=1):
            x1, y1, x2, y2 = _expand_box(det["box"], *image.size)
            face_crop = image.crop((x1, y1, x2, y2)).resize(
                (IMG_SIZE, IMG_SIZE)
            )
            embedding = face_recognizer.extract_from_pil(face_crop)
            candidates = face_recognizer.search(
                embedding, top_k=top_k, species=species
            )
            best = candidates[0] if candidates else None
            similarity = best["similarity"] if best else 0.0
            payload.append(
                {
                    "idx": index,
                    "box": det["box"],
                    "det_score": det["score"],
                    "pet_id": (
                        best["pet_id"]
                        if best and similarity >= MANUAL_REVIEW_THRESHOLD
                        else "Unknown"
                    ),
                    "similarity": similarity,
                    "confidence": best["confidence"] if best else "low",
                    "candidates": candidates,
                    "channel": "face",
                }
            )
        result["face"] = payload
        result["channel_used"] = "face"

    # ── Channel 2: Body detection + recognition ──
    if body_recognizer is not None and body_detector is not None:
        body_detections = body_detector.detect(image)
        if body_detections:
            payload = []
            for index, det in enumerate(body_detections, start=1):
                x1, y1, x2, y2 = _expand_box(det["box"], *image.size)
                body_crop = image.crop((x1, y1, x2, y2)).resize(
                    (224, 224)
                )
                embedding = body_recognizer.extract_from_pil(body_crop)
                candidates = body_recognizer.search(
                    embedding, top_k=top_k, species=species
                )
                best = candidates[0] if candidates else None
                similarity = best["similarity"] if best else 0.0
                payload.append(
                    {
                        "idx": index,
                        "box": det["box"],
                        "det_score": det["score"],
                        "pet_id": (
                            best["pet_id"]
                            if best and similarity >= MANUAL_REVIEW_THRESHOLD
                            else "Unknown"
                        ),
                        "similarity": similarity,
                        "confidence": best["confidence"] if best else "low",
                        "candidates": candidates,
                        "channel": "body",
                        "label": det.get("label", ""),
                    }
                )
            result["body"] = payload
            if not face_detections:
                result["channel_used"] = "body"
            else:
                result["channel_used"] = "both"

    # ── Merge: deduplicate by pet_id, keep highest similarity ──
    all_candidates: dict[str, dict[str, Any]] = {}
    for channel_key in ("face", "body"):
        for det in result.get(channel_key, []):
            for cand in det.get("candidates", []):
                pid = cand["pet_id"]
                existing = all_candidates.get(pid)
                if existing is None or cand["similarity"] > existing["similarity"]:
                    all_candidates[pid] = {**cand, "source_channel": channel_key}

    result["merged"] = sorted(
        all_candidates.values(), key=lambda x: x["similarity"], reverse=True
    )[:top_k]

    total_detections = len(result["face"]) + len(result["body"])
    result["elapsed_ms"] = round((time.time() - start) * 1000, 1)
    result["total"] = total_detections
    result["identified"] = sum(
        1
        for ch in ("face", "body")
        for d in result.get(ch, [])
        if d.get("pet_id") != "Unknown"
    )
    return result


class PetFacePipeline:
    """High-level pipeline wrapper used by the CLI and local demos."""

    def __init__(
        self,
        ckpt_path: str | Path = RECOGNIZER_CKPT,
        detector_path: str | Path | None = None,
        device: str | None = None,
        det_conf: float = DETECTION_CONF_THRESHOLD,
        gallery_backend: str | None = None,
    ) -> None:
        self.detector = load_detector(
            model_path=detector_path,
            device=device,
            conf_threshold=det_conf,
        )
        self.recognizer = load_recognizer(
            ckpt_path=ckpt_path,
            device=device,
            gallery_backend=gallery_backend,
        )

    def process_image(
        self,
        img_path: str | Path,
        output_path: str | Path | None = None,
        top_k: int = 5,
        species: str = DEFAULT_SPECIES,
    ) -> dict[str, Any]:
        source = Path(img_path)
        image = Image.open(source).convert("RGB")
        result = detect_and_recognize(
            image=image,
            detector=self.detector,
            recognizer=self.recognizer,
            top_k=top_k,
            species=species,
        )

        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        font = _load_font(22)
        for item in result["detections"]:
            x1, y1, x2, y2 = item["box"]
            color = (0, 160, 0) if item["pet_id"] != "Unknown" else (220, 60, 60)
            label = f'{item["pet_id"]} ({item["similarity"]:.2f})'
            draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=3)
            text_bbox = draw.textbbox((x1, y1), label, font=font)
            text_height = text_bbox[3] - text_bbox[1]
            text_width = text_bbox[2] - text_bbox[0]
            draw.rectangle(
                [(x1, max(0, y1 - text_height - 8)), (x1 + text_width + 8, y1)],
                fill=color,
            )
            draw.text((x1 + 4, max(0, y1 - text_height - 6)), label, fill="white", font=font)

        if output_path is None:
            output = source.parent / f"{source.stem}_detected{source.suffix}"
        else:
            output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        annotated.save(output)

        return {
            "input": str(source),
            "output": str(output),
            **result,
        }


def cmd_build(args: argparse.Namespace) -> None:
    recognizer = load_recognizer(
        ckpt_path=args.ckpt,
        device=args.device,
        gallery_backend=args.gallery_backend,
    )
    result = recognizer.build_gallery(args.data_dir, species=args.species)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_recognize(args: argparse.Namespace) -> None:
    pipeline = PetFacePipeline(
        ckpt_path=args.ckpt,
        detector_path=args.detector,
        device=args.device,
        det_conf=args.det_conf,
        gallery_backend=args.gallery_backend,
    )

    input_path = Path(args.input)
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if input_path.is_dir():
        output_dir = Path(args.output_dir or input_path / "detected_results")
        output_dir.mkdir(parents=True, exist_ok=True)
        batch_results: list[dict[str, Any]] = []
        for image_path in sorted(input_path.iterdir()):
            if image_path.suffix.lower() not in image_exts:
                continue
            result = pipeline.process_image(
                image_path,
                output_path=output_dir / f"{image_path.stem}_detected{image_path.suffix}",
                top_k=args.top_k,
                species=args.species,
            )
            batch_results.append(result)
            print(
                f'{image_path.name}: total={result["total"]}, '
                f'identified={result["identified"]}, elapsed={result["elapsed_ms"]}ms'
            )
        summary_path = output_dir / "batch_results.json"
        summary_path.write_text(
            json.dumps(batch_results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Batch summary written to {summary_path}")
    else:
        result = pipeline.process_image(
            input_path,
            output_path=args.output,
            top_k=args.top_k,
            species=args.species,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Cat-face recognition pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build gallery from cat folders")
    build_parser.add_argument("--data_dir", required=True)
    build_parser.add_argument("--ckpt", default=str(RECOGNIZER_CKPT))
    build_parser.add_argument("--device", default=None)
    build_parser.add_argument("--species", default=DEFAULT_SPECIES)
    build_parser.add_argument("--gallery_backend", default=GALLERY_BACKEND)
    build_parser.set_defaults(func=cmd_build)

    recognize_parser = subparsers.add_parser("recognize", help="Recognize a photo or folder")
    recognize_parser.add_argument("--input", required=True)
    recognize_parser.add_argument("--output", default=None)
    recognize_parser.add_argument("--output_dir", default=None)
    recognize_parser.add_argument("--ckpt", default=str(RECOGNIZER_CKPT))
    recognize_parser.add_argument("--detector", default=str(DETECTOR_CKPT))
    recognize_parser.add_argument("--device", default=None)
    recognize_parser.add_argument("--det_conf", type=float, default=DETECTION_CONF_THRESHOLD)
    recognize_parser.add_argument("--top_k", type=int, default=5)
    recognize_parser.add_argument("--species", default=DEFAULT_SPECIES)
    recognize_parser.add_argument("--gallery_backend", default=GALLERY_BACKEND)
    recognize_parser.set_defaults(func=cmd_recognize)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
