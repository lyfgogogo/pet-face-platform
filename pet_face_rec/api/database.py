"""Database models and session helpers for the platform backend."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import logging
import time

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from configs.config import DATABASE_URL, DB_INIT_MAX_RETRIES, DB_INIT_RETRY_INTERVAL


class Base(DeclarativeBase):
    pass


logger = logging.getLogger("petface.database")


connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, echo=False, future=True, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


class Pet(Base):
    __tablename__ = "pets"

    pet_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(128))
    species: Mapped[str] = mapped_column(String(32), default="cat")
    breed: Mapped[str] = mapped_column(String(128), default="")
    color: Mapped[str] = mapped_column(String(128), default="")
    photos: Mapped[list[str]] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(32), default="normal")
    # gallery_status: pending -> ready | failed
    gallery_status: Mapped[str] = mapped_column(String(32), default="pending")
    # embedding 向量持久化，供 gallery 写入失败时补偿重试
    embedding_json: Mapped[list | None] = mapped_column(JSON, nullable=True, default=None)
    # Body recognition fields (Phase 2)
    body_embedding_json: Mapped[list | None] = mapped_column(JSON, nullable=True, default=None)
    body_gallery_status: Mapped[str] = mapped_column(String(32), default="pending")
    gallery_retry_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )


class LostRecord(Base):
    __tablename__ = "lost_records"

    lost_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pet_id: Mapped[str] = mapped_column(String(64), ForeignKey("pets.pet_id"), index=True)
    lost_time: Mapped[str] = mapped_column(String(64))
    lost_location: Mapped[str] = mapped_column(String(255))
    description: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(32), default="searching")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Clue(Base):
    __tablename__ = "clues"

    clue_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    uploader_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    found_time: Mapped[str] = mapped_column(String(64))
    found_location: Mapped[str] = mapped_column(String(255))
    image_url: Mapped[str] = mapped_column(String(512))
    quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # process_status: pending -> processing -> done | failed
    process_status: Mapped[str] = mapped_column(String(32), default="pending")
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class MatchResult(Base):
    __tablename__ = "match_results"

    match_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    clue_id: Mapped[str] = mapped_column(String(64), ForeignKey("clues.clue_id"), index=True)
    pet_id: Mapped[str] = mapped_column(String(64), ForeignKey("pets.pet_id"), index=True)
    similarity: Mapped[float] = mapped_column(Float)
    confidence: Mapped[str] = mapped_column(String(16))
    owner_feedback: Mapped[str] = mapped_column(String(32), default="pending")
    review_status: Mapped[str] = mapped_column(String(32), default="pending")
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


def init_db() -> None:
    last_error: OperationalError | None = None
    for attempt in range(1, DB_INIT_MAX_RETRIES + 1):
        try:
            Base.metadata.create_all(bind=engine)
            return
        except OperationalError as exc:
            last_error = exc
            engine.dispose()
            if attempt >= DB_INIT_MAX_RETRIES:
                break
            logger.warning(
                "Database init attempt %d/%d failed, retrying in %.1fs: %s",
                attempt,
                DB_INIT_MAX_RETRIES,
                DB_INIT_RETRY_INTERVAL,
                exc,
            )
            time.sleep(DB_INIT_RETRY_INTERVAL)
    if last_error is not None:
        raise last_error


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
