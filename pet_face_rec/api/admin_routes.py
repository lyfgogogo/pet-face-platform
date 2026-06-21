"""Admin dashboard API for the pet finding platform."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import func, text
from sqlalchemy.orm import Session

from api.database import Clue, LostRecord, MatchResult, Pet, SessionLocal, get_db

router = APIRouter(prefix="/api/admin", tags=["admin"])


# ── Dashboard Stats ────────────────────────────────────────────────────

@router.get("/stats")
def get_stats(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Overview statistics for the dashboard."""
    total_pets = db.query(func.count(Pet.pet_id)).scalar() or 0
    total_lost = db.query(func.count(LostRecord.lost_id)).scalar() or 0
    searching = db.query(func.count(LostRecord.lost_id)).filter(LostRecord.status == "searching").scalar() or 0
    total_clues = db.query(func.count(Clue.clue_id)).scalar() or 0
    total_matches = db.query(func.count(MatchResult.match_id)).scalar() or 0
    confirmed = db.query(func.count(MatchResult.match_id)).filter(MatchResult.owner_feedback == "yes").scalar() or 0
    
    # Recent activity (last 7 days)
    week_ago = datetime.utcnow() - timedelta(days=7)
    new_pets_week = db.query(func.count(Pet.pet_id)).filter(Pet.created_at >= week_ago).scalar() or 0
    new_clues_week = db.query(func.count(Clue.clue_id)).filter(Clue.created_at >= week_ago).scalar() or 0
    
    # Gallery status
    gallery_ready = db.query(func.count(Pet.pet_id)).filter(Pet.gallery_status == "ready").scalar() or 0
    gallery_pending = db.query(func.count(Pet.pet_id)).filter(Pet.gallery_status == "pending").scalar() or 0
    
    # Match rate
    match_rate = round(confirmed / total_matches * 100, 1) if total_matches > 0 else 0.0
    
    return {
        "total_pets": total_pets,
        "total_lost": total_lost,
        "searching": searching,
        "total_clues": total_clues,
        "total_matches": total_matches,
        "confirmed_matches": confirmed,
        "match_rate": match_rate,
        "new_pets_week": new_pets_week,
        "new_clues_week": new_clues_week,
        "gallery_ready": gallery_ready,
        "gallery_pending": gallery_pending,
    }


# ── Pets Management ────────────────────────────────────────────────────

@router.get("/pets")
def list_pets(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    status: str | None = None,
    search: str | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List all registered pets with pagination and filters."""
    q = db.query(Pet)
    if status:
        q = q.filter(Pet.status == status)
    if search:
        q = q.filter(Pet.name.contains(search) | Pet.breed.contains(search) | Pet.pet_id.contains(search))
    
    total = q.count()
    pets = q.order_by(Pet.created_at.desc()).offset((page - 1) * size).limit(size).all()
    
    return {
        "total": total,
        "page": page,
        "size": size,
        "items": [
            {
                "pet_id": p.pet_id,
                "owner_id": p.owner_id,
                "name": p.name,
                "species": p.species,
                "breed": p.breed,
                "color": p.color,
                "status": p.status,
                "gallery_status": p.gallery_status,
                "photos": p.photos or [],
                "created_at": p.created_at.isoformat() if p.created_at else None,
            }
            for p in pets
        ],
    }


@router.get("/pets/{pet_id}")
def get_pet(pet_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Get detailed info for a single pet."""
    pet = db.get(Pet, pet_id)
    if not pet:
        raise HTTPException(404, "Pet not found")
    
    # Get related records
    lost_records = db.query(LostRecord).filter(LostRecord.pet_id == pet_id).all()
    matches = db.query(MatchResult).filter(MatchResult.pet_id == pet_id).all()
    
    return {
        "pet_id": pet.pet_id,
        "owner_id": pet.owner_id,
        "name": pet.name,
        "species": pet.species,
        "breed": pet.breed,
        "color": pet.color,
        "status": pet.status,
        "gallery_status": pet.gallery_status,
        "photos": pet.photos or [],
        "created_at": pet.created_at.isoformat() if pet.created_at else None,
        "lost_records": [
            {"lost_id": l.lost_id, "lost_time": l.lost_time, "lost_location": l.lost_location, "status": l.status}
            for l in lost_records
        ],
        "match_history": [
            {"match_id": m.match_id, "similarity": m.similarity, "confidence": m.confidence, "owner_feedback": m.owner_feedback}
            for m in matches
        ],
    }


@router.delete("/pets/{pet_id}")
def delete_pet(pet_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    """Delete a pet and all related records."""
    pet = db.get(Pet, pet_id)
    if not pet:
        raise HTTPException(404, "Pet not found")
    
    # Delete related records first
    db.query(MatchResult).filter(MatchResult.pet_id == pet_id).delete()
    db.query(LostRecord).filter(LostRecord.pet_id == pet_id).delete()
    db.delete(pet)
    db.commit()
    return {"status": "deleted", "pet_id": pet_id}


# ── Lost Reports Management ────────────────────────────────────────────

@router.get("/lost")
def list_lost(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    status: str | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List all lost pet reports."""
    q = db.query(LostRecord)
    if status:
        q = q.filter(LostRecord.status == status)
    
    total = q.count()
    records = q.order_by(LostRecord.created_at.desc()).offset((page - 1) * size).limit(size).all()
    
    items = []
    for r in records:
        pet = db.get(Pet, r.pet_id)
        items.append({
            "lost_id": r.lost_id,
            "pet_id": r.pet_id,
            "pet_name": pet.name if pet else "Unknown",
            "pet_breed": pet.breed if pet else "",
            "lost_time": r.lost_time,
            "lost_location": r.lost_location,
            "description": r.description,
            "status": r.status,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        })
    
    return {"total": total, "page": page, "size": size, "items": items}


@router.put("/lost/{lost_id}/status")
def update_lost_status(lost_id: str, body: dict, db: Session = Depends(get_db)) -> dict[str, str]:
    """Update lost report status (searching/found/closed)."""
    record = db.get(LostRecord, lost_id)
    if not record:
        raise HTTPException(404, "Lost record not found")
    
    new_status = body.get("status", "searching")
    record.status = new_status
    
    # Also update pet status if found
    if new_status == "found":
        pet = db.get(Pet, record.pet_id)
        if pet:
            pet.status = "normal"
    
    db.commit()
    return {"status": "updated", "lost_id": lost_id, "new_status": new_status}


# ── Clues Management ───────────────────────────────────────────────────

@router.get("/clues")
def list_clues(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    status: str | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List all submitted clues."""
    q = db.query(Clue)
    if status:
        q = q.filter(Clue.process_status == status)
    
    total = q.count()
    clues = q.order_by(Clue.created_at.desc()).offset((page - 1) * size).limit(size).all()
    
    return {
        "total": total,
        "page": page,
        "size": size,
        "items": [
            {
                "clue_id": c.clue_id,
                "uploader_id": c.uploader_id,
                "found_time": c.found_time,
                "found_location": c.found_location,
                "image_url": c.image_url,
                "quality_score": c.quality_score,
                "process_status": c.process_status,
                "retry_count": c.retry_count,
                "last_error": c.last_error,
                "created_at": c.created_at.isoformat() if c.created_at else None,
            }
            for c in clues
        ],
    }


@router.post("/clues/{clue_id}/retry")
def retry_clue(clue_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    """Manually retry a failed clue processing."""
    clue = db.get(Clue, clue_id)
    if not clue:
        raise HTTPException(404, "Clue not found")
    
    clue.process_status = "pending"
    clue.retry_count = 0
    clue.last_error = None
    db.commit()
    return {"status": "retry_queued", "clue_id": clue_id}


# ── Matches Management ─────────────────────────────────────────────────

@router.get("/matches")
def list_matches(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    feedback: str | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List all match results."""
    q = db.query(MatchResult)
    if feedback:
        q = q.filter(MatchResult.owner_feedback == feedback)
    
    total = q.count()
    matches = q.order_by(MatchResult.created_at.desc()).offset((page - 1) * size).limit(size).all()
    
    items = []
    for m in matches:
        pet = db.get(Pet, m.pet_id)
        clue = db.get(Clue, m.clue_id)
        items.append({
            "match_id": m.match_id,
            "clue_id": m.clue_id,
            "pet_id": m.pet_id,
            "pet_name": pet.name if pet else "Unknown",
            "similarity": m.similarity,
            "confidence": m.confidence,
            "owner_feedback": m.owner_feedback,
            "review_status": m.review_status,
            "found_location": clue.found_location if clue else "",
            "created_at": m.created_at.isoformat() if m.created_at else None,
        })
    
    return {"total": total, "page": page, "size": size, "items": items}


# ── System Health ──────────────────────────────────────────────────────

@router.get("/system")
def system_info(db: Session = Depends(get_db)) -> dict[str, Any]:
    """System health and model status."""
    import httpx
    from configs.config import AI_SERVICE_URL
    
    ai_status = "unknown"
    ai_details = {}
    try:
        r = httpx.get(f"{AI_SERVICE_URL}/health", timeout=5)
        if r.status_code == 200:
            ai_status = "healthy"
            ai_details = r.json()
    except Exception:
        ai_status = "unreachable"
    
    # DB check
    try:
        db.execute(text("SELECT 1"))
        db_status = "healthy"
    except Exception:
        db_status = "error"
    
    return {
        "database": db_status,
        "ai_service": ai_status,
        "ai_details": ai_details,
        "server_time": datetime.utcnow().isoformat(),
    }
