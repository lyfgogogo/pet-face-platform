"""User authentication routes: register, login, JWT token management."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import bcrypt
import jwt
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import String, DateTime, Boolean, func
from sqlalchemy.orm import Mapped, mapped_column, Session

from api.database import Base, get_db, SessionLocal

# ── Config ──────────────────────────────────────────────────────────────

JWT_SECRET = "petface-secret-key-change-in-production-2026"
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 72  # 3 days


# ── User Model ──────────────────────────────────────────────────────────

class User(Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    phone: Mapped[str | None] = mapped_column(String(20), unique=True, nullable=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(128))
    nickname: Mapped[str] = mapped_column(String(64), default="")
    avatar_url: Mapped[str] = mapped_column(String(512), default="")
    role: Mapped[str] = mapped_column(String(20), default="user")  # user / admin
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    last_login: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


# ── Pydantic Models ─────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=6, max_length=64)
    phone: str | None = None
    nickname: str = ""


class LoginRequest(BaseModel):
    username: str
    password: str


class UserProfile(BaseModel):
    nickname: str | None = None
    phone: str | None = None


# ── Helpers ─────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("utf-8"))


def create_token(user_id: str, role: str) -> str:
    payload = {
        "sub": user_id,
        "role": role,
        "exp": datetime.utcnow() + timedelta(hours=JWT_EXPIRE_HOURS),
        "iat": datetime.utcnow(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict[str, Any]:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid token")


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    """Extract and validate user from Authorization header."""
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(401, "Missing authorization token")
    
    token = auth[7:]
    payload = decode_token(token)
    user_id = payload.get("sub")
    
    user = db.get(User, user_id)
    if not user or not user.is_active:
        raise HTTPException(401, "User not found or deactivated")
    
    return user


def get_optional_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    """Same as get_current_user but returns None instead of raising."""
    try:
        return get_current_user(request, db)
    except HTTPException:
        return None


def require_admin(user: User = Depends(get_current_user)) -> User:
    """Require admin role."""
    if user.role != "admin":
        raise HTTPException(403, "Admin access required")
    return user


# ── Router ──────────────────────────────────────────────────────────────

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register")
def register(req: RegisterRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Register a new user."""
    # Check username uniqueness
    existing = db.query(User).filter(User.username == req.username).first()
    if existing:
        raise HTTPException(409, "用户名已存在")
    
    # Check phone uniqueness
    if req.phone:
        existing_phone = db.query(User).filter(User.phone == req.phone).first()
        if existing_phone:
            raise HTTPException(409, "该手机号已注册")
    
    from uuid import uuid4
    user = User(
        user_id=str(uuid4()),
        username=req.username,
        password_hash=hash_password(req.password),
        phone=req.phone,
        nickname=req.nickname or req.username,
    )
    db.add(user)
    db.commit()
    
    token = create_token(user.user_id, user.role)
    return {
        "status": "registered",
        "token": token,
        "user": {
            "user_id": user.user_id,
            "username": user.username,
            "nickname": user.nickname,
            "phone": user.phone,
            "role": user.role,
        },
    }


@router.post("/login")
def login(req: LoginRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Login with username and password."""
    user = db.query(User).filter(User.username == req.username).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(401, "用户名或密码错误")
    
    if not user.is_active:
        raise HTTPException(403, "账号已被禁用")
    
    user.last_login = datetime.utcnow()
    db.commit()
    
    token = create_token(user.user_id, user.role)
    return {
        "status": "ok",
        "token": token,
        "user": {
            "user_id": user.user_id,
            "username": user.username,
            "nickname": user.nickname,
            "phone": user.phone,
            "role": user.role,
            "avatar_url": user.avatar_url,
        },
    }


@router.get("/me")
def get_me(user: User = Depends(get_current_user)) -> dict[str, Any]:
    """Get current user profile."""
    return {
        "user_id": user.user_id,
        "username": user.username,
        "nickname": user.nickname,
        "phone": user.phone,
        "role": user.role,
        "avatar_url": user.avatar_url,
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "last_login": user.last_login.isoformat() if user.last_login else None,
    }


@router.put("/profile")
def update_profile(req: UserProfile, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict[str, str]:
    """Update user profile."""
    if req.nickname is not None:
        user.nickname = req.nickname
    if req.phone is not None:
        existing = db.query(User).filter(User.phone == req.phone, User.user_id != user.user_id).first()
        if existing:
            raise HTTPException(409, "该手机号已被其他账号使用")
        user.phone = req.phone
    db.commit()
    return {"status": "updated"}


@router.get("/users")
def list_users(
    page: int = 1,
    size: int = 20,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Admin: list all users."""
    total = db.query(func.count(User.user_id)).scalar() or 0
    users = db.query(User).order_by(User.created_at.desc()).offset((page - 1) * size).limit(size).all()
    return {
        "total": total,
        "items": [
            {
                "user_id": u.user_id,
                "username": u.username,
                "nickname": u.nickname,
                "phone": u.phone,
                "role": u.role,
                "is_active": u.is_active,
                "created_at": u.created_at.isoformat() if u.created_at else None,
                "last_login": u.last_login.isoformat() if u.last_login else None,
            }
            for u in users
        ],
    }
