"""Object storage adapter with local and S3-compatible backends."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from uuid import uuid4

from configs.config import (
    LOCAL_UPLOAD_ROOT,
    OBJECT_STORAGE_ACCESS_KEY,
    OBJECT_STORAGE_BUCKET,
    OBJECT_STORAGE_ENDPOINT,
    OBJECT_STORAGE_MODE,
    OBJECT_STORAGE_PUBLIC_BASE_URL,
    OBJECT_STORAGE_REGION,
    OBJECT_STORAGE_SECRET_KEY,
)


def build_object_key(prefix: str, original_filename: str | None) -> str:
    suffix = Path(original_filename or "upload.jpg").suffix or ".jpg"
    return f"{prefix.strip('/')}/{uuid4().hex}{suffix.lower()}"


def _content_type_for(key: str, provided: str | None) -> str:
    if provided:
        return provided
    guessed, _ = mimetypes.guess_type(key)
    return guessed or "application/octet-stream"


def upload_bytes(data: bytes, object_key: str, content_type: str | None = None) -> str:
    key = object_key.strip("/").replace("\\", "/")
    if OBJECT_STORAGE_MODE == "s3":
        import boto3

        client = boto3.client(
            "s3",
            endpoint_url=OBJECT_STORAGE_ENDPOINT or None,
            aws_access_key_id=OBJECT_STORAGE_ACCESS_KEY or None,
            aws_secret_access_key=OBJECT_STORAGE_SECRET_KEY or None,
            region_name=OBJECT_STORAGE_REGION,
        )
        client.put_object(
            Bucket=OBJECT_STORAGE_BUCKET,
            Key=key,
            Body=data,
            ContentType=_content_type_for(key, content_type),
        )
        if OBJECT_STORAGE_PUBLIC_BASE_URL:
            base = OBJECT_STORAGE_PUBLIC_BASE_URL.rstrip("/")
            return f"{base}/{key}"
        endpoint = OBJECT_STORAGE_ENDPOINT.rstrip("/")
        return f"{endpoint}/{OBJECT_STORAGE_BUCKET}/{key}"

    destination = LOCAL_UPLOAD_ROOT / key
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return f"/uploads/{key}"
