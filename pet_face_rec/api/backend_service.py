"""Business backend for pet registration, lost reports, and clue intake."""

from __future__ import annotations

import asyncio
import logging
from uuid import uuid4

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

from api.database import Clue, LostRecord, MatchResult, Pet, SessionLocal, get_db, init_db
from api.notifications import send_wechat_notify
from api.storage import build_object_key, upload_bytes
from configs.config import AI_SERVICE_URL, LOCAL_UPLOAD_ROOT, MAX_CLUE_RETRY
from pathlib import Path

# Include admin routes
from api.admin_routes import router as admin_router
from api.auth_routes import router as auth_router

logger = logging.getLogger("petface.backend")

app = FastAPI(title="PetFace Backend", version="1.0.0")
app.include_router(admin_router)
app.include_router(auth_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

LOCAL_UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(LOCAL_UPLOAD_ROOT)), name="uploads")

# Frontend is served via nginx (docker) or can be opened directly as files
# No static file mount here to avoid intercepting API routes


class LostReportRequest(BaseModel):
    pet_id: str
    lost_time: str
    lost_location: str
    description: str = ""


class MatchFeedbackRequest(BaseModel):
    owner_feedback: str
    review_status: str = "pending"


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/health")
async def health():
    return {"status": "ok"}


def _candidate_metadata(source: str, candidate: dict) -> dict:
    metadata = {"source": source}
    for key in ("detection_idx", "box", "det_score"):
        value = candidate.get(key)
        if value is not None:
            metadata[key] = value
    return metadata


# ---------------------------------------------------------------------------
# P0-1: 宠物注册 — pending-first 双写一致性
#   1. 提取 embedding (失败直接 502，不写 DB)
#   2. 先写 MySQL (gallery_status=pending, embedding_json 持久化)
#   3. 写 Milvus /register_gallery
#   4. 成功 -> gallery_status=ready，清除 embedding_json
#   5. 失败 -> 保留 pending + embedding_json，retry_worker 补偿
# ---------------------------------------------------------------------------
@app.post("/api/pets/register")
async def register_pet(
    owner_id: str = Form(...),
    name: str = Form(...),
    species: str = Form("cat"),
    breed: str = Form(""),
    color: str = Form(""),
    photos: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    if len(photos) < 1 or len(photos) > 5:
        raise HTTPException(
            status_code=400,
            detail="Please upload between 1 and 5 pet profile photos.",
        )

    uploaded_urls: list[str] = []
    ai_files = []
    for photo in photos:
        data = await photo.read()
        if not data:
            continue
        key = build_object_key("pets", photo.filename)
        uploaded_urls.append(upload_bytes(data, key, photo.content_type))
        ai_files.append(
            (
                "files",
                (
                    photo.filename or "pet.jpg",
                    data,
                    photo.content_type or "image/jpeg",
                ),
            )
        )

    if not ai_files:
        raise HTTPException(status_code=400, detail="No usable photo data was uploaded.")

    # Step 1: 提取 embedding（失败直接报错，不写 DB）
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(f"{AI_SERVICE_URL}/extract", files=ai_files)
    if response.status_code != 200:
        raise HTTPException(status_code=502, detail=response.text)
    ai_result = response.json()

    pet_id = str(uuid4())
    embedding = ai_result["embedding"]

    # Step 2: 先写 MySQL (gallery_status=pending)
    pet = Pet(
        pet_id=pet_id,
        owner_id=owner_id,
        name=name,
        species=species,
        breed=breed,
        color=color,
        photos=uploaded_urls,
        status="normal",
        gallery_status="pending",
        embedding_json=embedding,  # 持久化供补偿重试
    )
    db.add(pet)
    db.commit()

    # Step 3: 写 Milvus
    gallery_ok = False
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            gr = await client.post(
                f"{AI_SERVICE_URL}/register_gallery",
                json={
                    "pet_id": pet_id,
                    "embedding": embedding,
                    "species": species,
                    "metadata": {"photo_count": ai_result["valid_count"]},
                },
            )
        gallery_ok = gr.status_code == 200
    except Exception as exc:
        logger.warning("Gallery registration failed for pet %s: %s", pet_id, exc)

    # Step 4: 更新状态
    if gallery_ok:
        pet.gallery_status = "ready"
        pet.embedding_json = None  # Milvus 已有，清除 DB 缓存
    else:
        logger.warning(
            "Pet %s saved with gallery_status=pending — retry_worker will compensate", pet_id
        )
    db.commit()

    # Step 5: 尝试提取身体嵌入 (non-blocking, failure is OK)
    body_ok = False
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            body_resp = await client.post(f"{AI_SERVICE_URL}/extract_body", files=ai_files)
        if body_resp.status_code == 200:
            body_result = body_resp.json()
            body_embedding = body_result["embedding"]
            pet.body_embedding_json = body_embedding
            db.commit()
            # Register in body gallery
            async with httpx.AsyncClient(timeout=30) as client:
                bgr = await client.post(
                    f"{AI_SERVICE_URL}/register_body_gallery",
                    json={
                        "pet_id": pet_id,
                        "embedding": body_embedding,
                        "species": species,
                        "metadata": {"photo_count": body_result["valid_count"]},
                    },
                )
            body_ok = bgr.status_code == 200
            if body_ok:
                pet.body_gallery_status = "ready"
                pet.body_embedding_json = None
                db.commit()
    except Exception as exc:
        logger.info("Body extraction skipped for pet %s (non-critical): %s", pet_id, exc)

    return {
        "status": "registered" if gallery_ok else "registered_gallery_pending",
        "pet_id": pet_id,
        "photos": uploaded_urls,
        "valid_photos": ai_result["valid_count"],
        "gallery_ready": gallery_ok,
        "body_gallery_ready": body_ok,
        "errors": ai_result.get("errors", []),
    }


@app.post("/api/lost/report")
async def report_lost(request: LostReportRequest, db: Session = Depends(get_db)):
    pet = db.get(Pet, request.pet_id)
    if pet is None:
        raise HTTPException(status_code=404, detail="Pet profile not found.")

    pet.status = "lost"
    lost_record = LostRecord(
        lost_id=str(uuid4()),
        pet_id=request.pet_id,
        lost_time=request.lost_time,
        lost_location=request.lost_location,
        description=request.description,
        status="searching",
    )
    db.add(lost_record)
    db.commit()
    return {"status": "reported", "lost_id": lost_record.lost_id}


# ---------------------------------------------------------------------------
# P0-2: 线索提交 — 先存后搜（异步 AI 搜索）
#   1. 上传图片到对象存储
#   2. 立即写 Clue (process_status=pending) 并返回 clue_id
#   3. BackgroundTask 异步调用 AI /search
#   4. AI 失败 -> 更新 retry_count/last_error，retry_worker 补偿
# ---------------------------------------------------------------------------
@app.post("/api/clues/submit")
async def submit_clue(
    found_location: str = Form(...),
    found_time: str = Form(...),
    photo: UploadFile = File(...),
    uploader_id: str | None = Form(None),
    background_tasks: BackgroundTasks = None,
    db: Session = Depends(get_db),
):
    # Step 1: 上传图片（失败才阻塞，业务必要）
    data = await photo.read()
    key = build_object_key("clues", photo.filename)
    image_url = upload_bytes(data, key, photo.content_type)

    # Step 2: 先保存线索，立即返回 clue_id
    clue_id = str(uuid4())
    clue = Clue(
        clue_id=clue_id,
        uploader_id=uploader_id,
        found_time=found_time,
        found_location=found_location,
        image_url=image_url,
        process_status="pending",
    )
    db.add(clue)
    db.commit()

    # Step 3: 后台跑 AI 搜索，不阻塞响应
    file_tuple = (photo.filename or "clue.jpg", data, photo.content_type or "image/jpeg")
    background_tasks.add_task(
        _run_clue_ai_search,
        clue_id=clue_id,
        found_location=found_location,
        file_tuple=file_tuple,
    )

    return {
        "status": "accepted",
        "clue_id": clue_id,
        "message": "Clue saved. AI matching is running in background.",
    }


async def _run_clue_ai_search(
    clue_id: str,
    found_location: str,
    file_tuple: tuple,
) -> None:
    """后台任务：AI 搜索 -> 写 MatchResult -> 通知主人。"""
    with SessionLocal() as db:
        clue = db.get(Clue, clue_id)
        if clue is None:
            return

        clue.process_status = "processing"
        db.commit()

        try:
            async with httpx.AsyncClient(timeout=90) as client:
                # Use dual-channel search (face + body) for better matching
                response = await client.post(
                    f"{AI_SERVICE_URL}/search_dual",
                    params={"top_k": 5},
                    files={"file": file_tuple},
                )
            if response.status_code != 200:
                raise RuntimeError(f"AI /search {response.status_code}: {response.text}")
            ai_result = response.json()

        except Exception as exc:
            clue.retry_count = (clue.retry_count or 0) + 1
            clue.last_error = str(exc)[:512]
            clue.process_status = "failed" if clue.retry_count >= MAX_CLUE_RETRY else "pending"
            db.commit()
            logger.error(
                "Clue %s AI search failed (attempt %d): %s", clue_id, clue.retry_count, exc
            )
            return

        clue.quality_score = (ai_result.get("quality") or {}).get("score")
        channel_used = ai_result.get("channel_used", "unknown")

        candidates = ai_result.get("candidates", [])
        notified_owner_ids: set[str] = set()
        for candidate in candidates:
            pet_id = candidate["pet_id"]
            match = MatchResult(
                match_id=str(uuid4()),
                clue_id=clue_id,
                pet_id=pet_id,
                similarity=float(candidate["similarity"]),
                confidence=candidate["confidence"],
                owner_feedback="pending",
                review_status="pending",
                metadata_json=_candidate_metadata("ai_search", candidate),
            )
            db.add(match)

            # P1 修复：通知改 fire-and-forget，不阻塞 DB 写入
            if candidate["confidence"] == "high":
                pet = db.get(Pet, pet_id)
                if pet and pet.status == "lost" and pet.owner_id not in notified_owner_ids:
                    asyncio.create_task(_notify_owner_async(pet.owner_id, candidate, found_location))
                    notified_owner_ids.add(pet.owner_id)

        clue.process_status = "done"
        db.commit()
        logger.info(
            "Clue %s done: %d candidates (channel=%s)", clue_id, len(candidates), channel_used
        )


async def _notify_owner_async(owner_id: str, candidate: dict, found_location: str) -> None:
    """Fire-and-forget 微信通知。"""
    try:
        send_wechat_notify(owner_id, candidate, found_location)
    except Exception as exc:
        logger.warning("Owner notification failed for %s: %s", owner_id, exc)


@app.get("/api/clues/{clue_id}/status")
async def get_clue_status(clue_id: str, db: Session = Depends(get_db)):
    """查询线索处理进度：pending / processing / done / failed。"""
    clue = db.get(Clue, clue_id)
    if clue is None:
        raise HTTPException(status_code=404, detail="Clue record not found.")
    return {
        "clue_id": clue_id,
        "process_status": clue.process_status,
        "retry_count": clue.retry_count,
        "last_error": clue.last_error,
    }


@app.get("/api/matches/{clue_id}")
async def get_matches(clue_id: str, db: Session = Depends(get_db)):
    clue = db.get(Clue, clue_id)
    if clue is None:
        raise HTTPException(status_code=404, detail="Clue record not found.")

    matches = (
        db.query(MatchResult)
        .filter(MatchResult.clue_id == clue_id)
        .order_by(MatchResult.similarity.desc())
        .all()
    )
    return {
        "clue_id": clue_id,
        "image_url": clue.image_url,
        "process_status": clue.process_status,
        "matches": [
            {
                "match_id": item.match_id,
                "pet_id": item.pet_id,
                "similarity": item.similarity,
                "confidence": item.confidence,
                "owner_feedback": item.owner_feedback,
                "review_status": item.review_status,
                "metadata": item.metadata_json or {},
            }
            for item in matches
        ],
    }


@app.post("/api/matches/{match_id}/feedback")
async def submit_feedback(
    match_id: str,
    request: MatchFeedbackRequest,
    db: Session = Depends(get_db),
):
    match = db.get(MatchResult, match_id)
    if match is None:
        raise HTTPException(status_code=404, detail="Match record not found.")
    match.owner_feedback = request.owner_feedback
    match.review_status = request.review_status
    db.commit()
    return {
        "status": "updated",
        "match_id": match_id,
        "owner_feedback": match.owner_feedback,
        "review_status": match.review_status,
    }
