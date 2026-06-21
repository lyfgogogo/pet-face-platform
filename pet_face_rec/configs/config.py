"""Central runtime configuration for the cat-face recognition platform."""

from __future__ import annotations

import os
from pathlib import Path


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULTS_DIR = BASE_DIR / "results"
UPLOAD_DIR = BASE_DIR / "uploads"

PETFACE_CAT_DIR = DATA_DIR / "petface_cat"
PETFACE_DETECTION_DIR = DATA_DIR / "petface_detection"
PETFACE_SPLIT_FILE = PETFACE_CAT_DIR / "split.json"

DETECTOR_CKPT = Path(
    os.getenv(
        "PETFACE_DETECTOR_CKPT",
        str(CHECKPOINT_DIR / "detector_petface" / "best.pth"),
    )
)
RECOGNIZER_CKPT = Path(
    os.getenv(
        "PETFACE_RECOGNIZER_CKPT",
        str(CHECKPOINT_DIR / "petface_training" / "best_model.pth"),
    )
)
GALLERY_PATH = Path(
    os.getenv(
        "PETFACE_GALLERY_JSON",
        str(CHECKPOINT_DIR / "petface_training" / "gallery.json"),
    )
)

DEFAULT_SPECIES = "cat"
SUPPORTED_SPECIES = ("cat",)

IMG_SIZE = int(os.getenv("PETFACE_IMG_SIZE", "112"))
EMBEDDING_SIZE = int(os.getenv("PETFACE_EMBEDDING_SIZE", "512"))
NUM_CLASSES = int(os.getenv("PETFACE_NUM_CLASSES", "0"))
NUM_DETECTOR_CLASSES = int(os.getenv("PETFACE_DETECTOR_NUM_CLASSES", "2"))

BATCH_SIZE = int(os.getenv("PETFACE_BATCH_SIZE", "32"))
NUM_EPOCHS = int(os.getenv("PETFACE_NUM_EPOCHS", "100"))
NUM_WORKERS = int(os.getenv("PETFACE_NUM_WORKERS", "0"))
PIN_MEMORY = _env_flag("PETFACE_PIN_MEMORY", False)

LR = float(os.getenv("PETFACE_LR", "0.0005"))
WEIGHT_DECAY = float(os.getenv("PETFACE_WEIGHT_DECAY", "0.0005"))
MOMENTUM = float(os.getenv("PETFACE_MOMENTUM", "0.9"))

ARC_MARGIN = float(os.getenv("PETFACE_ARC_MARGIN", "0.5"))
ARC_SCALE = float(os.getenv("PETFACE_ARC_SCALE", "64.0"))
CENTER_LOSS_WEIGHT = float(os.getenv("PETFACE_CENTER_LOSS_WEIGHT", "0.001"))

DETECTION_CONF_THRESHOLD = float(os.getenv("PETFACE_DET_CONF", "0.5"))
AUTO_NOTIFY_THRESHOLD = float(os.getenv("PETFACE_AUTO_NOTIFY_THRESHOLD", "0.90"))
MANUAL_REVIEW_THRESHOLD = float(os.getenv("PETFACE_MANUAL_REVIEW_THRESHOLD", "0.60"))
LOW_CONFIDENCE_THRESHOLD = MANUAL_REVIEW_THRESHOLD
RECOGNITION_THRESHOLD = float(
    os.getenv("PETFACE_RECOGNITION_DISTANCE", str(1.0 - MANUAL_REVIEW_THRESHOLD))
)

# ── Body detection (YOLOv8) ──────────────────────────────────────────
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
MILVUS_BODY_COLLECTION = os.getenv(
    "PETFACE_MILVUS_BODY_COLLECTION", "petface_body_gallery"
)

QUALITY_MIN_CLARITY = float(os.getenv("PETFACE_MIN_CLARITY", "80.0"))
QUALITY_MIN_BRIGHTNESS = float(os.getenv("PETFACE_MIN_BRIGHTNESS", "40.0"))
QUALITY_MAX_BRIGHTNESS = float(os.getenv("PETFACE_MAX_BRIGHTNESS", "220.0"))
QUALITY_MIN_CONTRAST = float(os.getenv("PETFACE_MIN_CONTRAST", "20.0"))
QUALITY_MIN_EDGE = int(os.getenv("PETFACE_MIN_EDGE", "200"))

APP_ENV = os.getenv("APP_ENV", "development")
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
AI_SERVICE_HOST = os.getenv("AI_SERVICE_HOST", "0.0.0.0")
AI_SERVICE_PORT = int(os.getenv("AI_SERVICE_PORT", "8001"))
AI_SERVICE_URL = os.getenv(
    "AI_SERVICE_URL", f"http://localhost:{AI_SERVICE_PORT}"
)

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{(BASE_DIR / 'petface.db').as_posix()}",
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

OBJECT_STORAGE_MODE = os.getenv("OBJECT_STORAGE_MODE", "local")
OBJECT_STORAGE_BUCKET = os.getenv("OBJECT_STORAGE_BUCKET", "petface")
OBJECT_STORAGE_ENDPOINT = os.getenv("OBJECT_STORAGE_ENDPOINT", "")
OBJECT_STORAGE_REGION = os.getenv("OBJECT_STORAGE_REGION", "us-east-1")
OBJECT_STORAGE_ACCESS_KEY = os.getenv("OBJECT_STORAGE_ACCESS_KEY", "")
OBJECT_STORAGE_SECRET_KEY = os.getenv("OBJECT_STORAGE_SECRET_KEY", "")
OBJECT_STORAGE_PUBLIC_BASE_URL = os.getenv("OBJECT_STORAGE_PUBLIC_BASE_URL", "")
LOCAL_UPLOAD_ROOT = Path(
    os.getenv("LOCAL_UPLOAD_ROOT", str(UPLOAD_DIR / "oss"))
)

MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "pet_gallery")
MILVUS_METRIC_TYPE = os.getenv("MILVUS_METRIC_TYPE", "COSINE")
MILVUS_INDEX_TYPE = os.getenv("MILVUS_INDEX_TYPE", "HNSW")

USE_JSON_GALLERY_FALLBACK = _env_flag("PETFACE_JSON_GALLERY_FALLBACK", True)
GALLERY_BACKEND = os.getenv(
    "PETFACE_GALLERY_BACKEND",
    "json" if APP_ENV != "production" else "milvus",
)

CKPT_DIR = str(CHECKPOINT_DIR)
RESULT_DIR = str(RESULTS_DIR)
RAW_DIR = str(PETFACE_CAT_DIR)
PROC_DIR = str(DATA_DIR / "processed")
ANN_DIR = str(DATA_DIR / "annotations")


# 补偿重试限制
GALLERY_MAX_RETRY = int(os.getenv("PETFACE_GALLERY_MAX_RETRY", "5"))
MAX_CLUE_RETRY = int(os.getenv("PETFACE_MAX_CLUE_RETRY", "3"))
DB_INIT_MAX_RETRIES = int(os.getenv("PETFACE_DB_INIT_MAX_RETRIES", "30"))
DB_INIT_RETRY_INTERVAL = float(os.getenv("PETFACE_DB_INIT_RETRY_INTERVAL", "2"))


def ensure_runtime_directories() -> None:
    for path in (
        PETFACE_CAT_DIR,
        PETFACE_DETECTION_DIR,
        RESULTS_DIR,
        LOCAL_UPLOAD_ROOT,
        CHECKPOINT_DIR / "detector_petface",
        CHECKPOINT_DIR / "petface_training",
        CHECKPOINT_DIR / "petface_body_training",
    ):
        path.mkdir(parents=True, exist_ok=True)


ensure_runtime_directories()
