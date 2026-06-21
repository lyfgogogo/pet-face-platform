"""
Background retry worker: compensates failed gallery registrations and clue AI searches.

Run as sidecar or scheduled task:
    cd pet_face_rec
    python -m api.retry_worker
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from urllib.parse import urlparse
from uuid import uuid4

import httpx

from api.database import Clue, MatchResult, Pet, SessionLocal, init_db
from api.notifications import send_wechat_notify
from configs.config import (
    AI_SERVICE_URL,
    GALLERY_MAX_RETRY,
    LOCAL_UPLOAD_ROOT,
    MAX_CLUE_RETRY,
    OBJECT_STORAGE_BUCKET,
    OBJECT_STORAGE_ENDPOINT,
    OBJECT_STORAGE_MODE,
    OBJECT_STORAGE_PUBLIC_BASE_URL,
)

logger = logging.getLogger("petface.retry_worker")


def _candidate_metadata(source: str, candidate: dict) -> dict:
    metadata = {"source": source}
    for key in ("detection_idx", "box", "det_score"):
        value = candidate.get(key)
        if value is not None:
            metadata[key] = value
    return metadata


async def retry_pending_gallery() -> int:
    """重试 gallery_status=pending 的宠物向量注册。"""
    fixed = 0
    with SessionLocal() as db:
        pets = (
            db.query(Pet)
            .filter(
                Pet.gallery_status == "pending",
                Pet.embedding_json.isnot(None),
                Pet.gallery_retry_count < GALLERY_MAX_RETRY,
            )
            .all()
        )

        for pet in pets:
            try:
                async with httpx.AsyncClient(timeout=30) as client:
                    resp = await client.post(
                        f"{AI_SERVICE_URL}/register_gallery",
                        json={
                            "pet_id": pet.pet_id,
                            "embedding": pet.embedding_json,
                            "species": pet.species,
                            "metadata": {"source": "retry_worker"},
                        },
                    )
                if resp.status_code == 200:
                    pet.gallery_status = "ready"
                    pet.embedding_json = None
                    fixed += 1
                    logger.info("Gallery retry OK: pet=%s", pet.pet_id)
                else:
                    pet.gallery_retry_count += 1
                    logger.warning(
                        "Gallery retry failed pet=%s attempt=%d: %s",
                        pet.pet_id,
                        pet.gallery_retry_count,
                        resp.text,
                    )
            except Exception as exc:
                pet.gallery_retry_count += 1
                logger.warning("Gallery retry exc pet=%s: %s", pet.pet_id, exc)

            if pet.gallery_retry_count >= GALLERY_MAX_RETRY and pet.gallery_status != "ready":
                pet.gallery_status = "failed"
                logger.error("Pet %s gallery permanently failed after %d attempts", pet.pet_id, GALLERY_MAX_RETRY)

            db.commit()

    return fixed


async def retry_pending_clues() -> int:
    """重试 process_status=pending 且超过 5 分钟的线索。"""
    fixed = 0
    cutoff = datetime.utcnow() - timedelta(minutes=5)

    with SessionLocal() as db:
        clues = (
            db.query(Clue)
            .filter(
                Clue.process_status == "pending",
                Clue.created_at < cutoff,
                Clue.retry_count < MAX_CLUE_RETRY,
            )
            .all()
        )

        for clue in clues:
            try:
                image_data = await _fetch_image(clue.image_url)
                if image_data is None:
                    logger.warning("Cannot fetch image for clue %s, skip", clue.clue_id)
                    continue

                async with httpx.AsyncClient(timeout=90) as client:
                    resp = await client.post(
                        f"{AI_SERVICE_URL}/search",
                        params={"top_k": 5},
                        files={"file": ("clue.jpg", image_data, "image/jpeg")},
                    )
                if resp.status_code != 200:
                    raise RuntimeError(f"/search returned {resp.status_code}: {resp.text}")

                ai_result = resp.json()
                candidates = ai_result.get("candidates", [])

                for candidate in candidates:
                    pet_id = candidate["pet_id"]
                    exists = (
                        db.query(MatchResult)
                        .filter(
                            MatchResult.clue_id == clue.clue_id,
                            MatchResult.pet_id == pet_id,
                        )
                        .first()
                    )
                    if not exists:
                        db.add(
                            MatchResult(
                                match_id=str(uuid4()),
                                clue_id=clue.clue_id,
                                pet_id=pet_id,
                                similarity=float(candidate["similarity"]),
                                confidence=candidate["confidence"],
                                owner_feedback="pending",
                                review_status="pending",
                                metadata_json=_candidate_metadata("retry_worker", candidate),
                            )
                        )

                    if candidate["confidence"] == "high":
                        pet = db.get(Pet, pet_id)
                        if pet and pet.status == "lost":
                            try:
                                send_wechat_notify(pet.owner_id, candidate, clue.found_location)
                            except Exception as ne:
                                logger.warning("Notify failed: %s", ne)

                clue.quality_score = (ai_result.get("quality") or {}).get("score")
                clue.process_status = "done"
                fixed += 1
                logger.info("Clue retry OK: clue=%s", clue.clue_id)

            except Exception as exc:
                clue.retry_count = (clue.retry_count or 0) + 1
                clue.last_error = str(exc)[:512]
                if clue.retry_count >= MAX_CLUE_RETRY:
                    clue.process_status = "failed"
                    logger.error(
                        "Clue %s permanently failed after %d attempts", clue.clue_id, MAX_CLUE_RETRY
                    )
                logger.warning(
                    "Clue retry failed clue=%s attempt=%d: %s", clue.clue_id, clue.retry_count, exc
                )

            db.commit()

    return fixed


async def _fetch_image(image_url: str) -> bytes | None:
    """根据存储模式读取图片字节。"""
    if OBJECT_STORAGE_MODE == "local":
        # 本地存储：去掉 /uploads/ 前缀后拼接本地路径
        rel = image_url.lstrip("/")
        if rel.startswith("uploads/"):
            rel = rel[len("uploads/"):]
        local = LOCAL_UPLOAD_ROOT / rel
        if local.exists():
            return local.read_bytes()
        return None
    fetch_url = _resolve_object_fetch_url(image_url)
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(fetch_url)
        return r.content if r.status_code == 200 else None
    except Exception as exc:
        logger.warning("Fetch image failed %s via %s: %s", image_url, fetch_url, exc)
        return None


def _resolve_object_fetch_url(image_url: str) -> str:
    endpoint = OBJECT_STORAGE_ENDPOINT.strip().rstrip("/")
    if not endpoint:
        return image_url

    parsed_image = urlparse(image_url)
    path = parsed_image.path or ""
    bucket_prefix = f"/{OBJECT_STORAGE_BUCKET}/"
    if path.startswith(bucket_prefix):
        return f"{endpoint}{path}"

    public_base = OBJECT_STORAGE_PUBLIC_BASE_URL.strip()
    if public_base:
        public_path = urlparse(public_base).path.rstrip("/")
        if public_path and path.startswith(f"{public_path}/"):
            object_key = path[len(public_path) + 1 :].lstrip("/")
            if object_key:
                return f"{endpoint}/{OBJECT_STORAGE_BUCKET}/{object_key}"

    return image_url


async def retry_once() -> dict:
    """执行一轮补偿重试，返回修复数量。"""
    g = await retry_pending_gallery()
    c = await retry_pending_clues()
    result = {"gallery_fixed": g, "clue_fixed": c}
    logger.info("retry_once result: %s", result)
    return result


async def _loop(interval: int = 60) -> None:
    logger.info("Retry worker started (interval=%ds)", interval)
    while True:
        try:
            await retry_once()
        except Exception as exc:
            logger.error("Retry loop unhandled error: %s", exc)
        await asyncio.sleep(interval)


if __name__ == "__main__":
    import logging as _l
    _l.basicConfig(level=_l.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    init_db()  # ← 加这行，启动时建表
    asyncio.run(_loop())

