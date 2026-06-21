"""Smoke-test the PetFace runtime with real AI health and mocked business flows."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import io
import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent


def _make_image_bytes(size: tuple[int, int] = (320, 320), color: tuple[int, int, int] = (150, 150, 150)) -> bytes:
    image = Image.new("RGB", size, color)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


@contextmanager
def _temporary_env(updates: dict[str, str]):
    original = {key: os.environ.get(key) for key in updates}
    try:
        os.environ.update(updates)
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _clear_modules(*names: str) -> None:
    for name in names:
        sys.modules.pop(name, None)


def _reload(module_name: str) -> ModuleType:
    return importlib.import_module(module_name)


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload, ensure_ascii=False)

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeAsyncClient:
    search_pet_id = "pet-flow-target"

    def __init__(self, *args, **kwargs) -> None:
        _ = args, kwargs

    async def __aenter__(self) -> "_FakeAsyncClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        _ = exc_type, exc, tb

    async def post(
        self,
        url: str,
        files: Any = None,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> _FakeResponse:
        _ = files, params
        if url.endswith("/extract"):
            return _FakeResponse(
                200,
                {
                    "embedding": [0.01] * 512,
                    "valid_count": 2,
                    "errors": [],
                    "qualities": [],
                },
            )
        if url.endswith("/register_gallery"):
            if json and json.get("pet_id"):
                type(self).search_pet_id = str(json["pet_id"])
            return _FakeResponse(200, {"status": "ok", "pet_id": (json or {}).get("pet_id")})
        if url.endswith("/search"):
            return _FakeResponse(
                200,
                {
                    "status": "ok",
                    "quality": {"score": 0.93, "is_valid": True},
                    "candidates": [
                        {
                            "pet_id": type(self).search_pet_id,
                            "similarity": 0.95,
                            "confidence": "high",
                            "detection_idx": 1,
                            "box": [10, 10, 180, 180],
                            "det_score": 0.98,
                        }
                    ],
                    "detections": [],
                },
            )
        return _FakeResponse(404, {"detail": f"Unhandled fake URL: {url}"})


def run_ai_health() -> dict[str, Any]:
    _clear_modules("api.ai_service")
    ai_service = _reload("api.ai_service")
    sample = _make_image_bytes()

    with TestClient(ai_service.app) as client:
        health = client.get("/health")
        if health.status_code != 200:
            raise RuntimeError(f"AI /health failed: {health.status_code} {health.text}")
        health_payload = health.json()

        quality = client.post(
            "/quality_check",
            files={"file": ("quality.jpg", sample, "image/jpeg")},
        )
        if quality.status_code != 200:
            raise RuntimeError(
                f"AI /quality_check failed: {quality.status_code} {quality.text}"
            )
        quality_payload = quality.json()

    return {
        "health": health_payload,
        "quality_check": quality_payload,
    }


def run_mocked_backend_flow() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="petface-smoke-") as temp_dir:
        temp_root = Path(temp_dir)
        database = None
        env_context = _temporary_env(
            {
                "DATABASE_URL": f"sqlite:///{(temp_root / 'petface_smoke.db').as_posix()}",
                "AI_SERVICE_URL": "http://fake-ai",
                "OBJECT_STORAGE_MODE": "local",
                "LOCAL_UPLOAD_ROOT": str(temp_root / "uploads"),
            }
        )
        env_context.__enter__()
        try:
            _clear_modules(
                "configs.config",
                "api.database",
                "api.storage",
                "api.backend_service",
                "api.retry_worker",
            )
            backend_service = _reload("api.backend_service")
            database = _reload("api.database")
            retry_worker = _reload("api.retry_worker")

            photo_a = _make_image_bytes(color=(160, 160, 160))
            photo_b = _make_image_bytes(color=(170, 170, 170))
            clue_photo = _make_image_bytes(color=(180, 180, 180))

            with patch.object(backend_service.httpx, "AsyncClient", _FakeAsyncClient):
                with TestClient(backend_service.app) as client:
                    register = client.post(
                        "/api/pets/register",
                        data={
                            "owner_id": "owner-1",
                            "name": "Milo",
                            "species": "cat",
                            "breed": "Mixed",
                            "color": "Gray",
                        },
                        files=[
                            ("photos", ("pet-a.jpg", photo_a, "image/jpeg")),
                            ("photos", ("pet-b.jpg", photo_b, "image/jpeg")),
                        ],
                    )
                    if register.status_code != 200:
                        raise RuntimeError(
                            f"Register flow failed: {register.status_code} {register.text}"
                        )
                    pet_payload = register.json()
                    pet_id = pet_payload["pet_id"]

                    lost = client.post(
                        "/api/lost/report",
                        json={
                            "pet_id": pet_id,
                            "lost_time": "2026-04-21T10:00:00",
                            "lost_location": "Shanghai",
                            "description": "gray cat",
                        },
                    )
                    if lost.status_code != 200:
                        raise RuntimeError(f"Lost report failed: {lost.status_code} {lost.text}")

                    clue = client.post(
                        "/api/clues/submit",
                        data={
                            "found_location": "Shanghai",
                            "found_time": "2026-04-21T11:00:00",
                            "uploader_id": "helper-1",
                        },
                        files={"photo": ("clue.jpg", clue_photo, "image/jpeg")},
                    )
                    if clue.status_code != 200:
                        raise RuntimeError(f"Clue submit failed: {clue.status_code} {clue.text}")

                    clue_id = clue.json()["clue_id"]
                    for _ in range(20):
                        status = client.get(f"/api/clues/{clue_id}/status")
                        status_payload = status.json()
                        if status_payload["process_status"] == "done":
                            break
                        time.sleep(0.1)
                    else:
                        raise RuntimeError("Clue background search did not finish during smoke test.")

                    matches = client.get(f"/api/matches/{clue_id}")
                    if matches.status_code != 200:
                        raise RuntimeError(
                            f"Match query failed: {matches.status_code} {matches.text}"
                        )
                    matches_payload = matches.json()
                    if not matches_payload["matches"]:
                        raise RuntimeError("No matches were created for the submitted clue.")
                    match_id = matches_payload["matches"][0]["match_id"]

                    feedback = client.post(
                        f"/api/matches/{match_id}/feedback",
                        json={
                            "owner_feedback": "confirmed",
                            "review_status": "approved",
                        },
                    )
                    if feedback.status_code != 200:
                        raise RuntimeError(
                            f"Feedback flow failed: {feedback.status_code} {feedback.text}"
                        )

            upload_root = temp_root / "uploads"
            retry_image_path = upload_root / "clues" / "retry.jpg"
            retry_image_path.parent.mkdir(parents=True, exist_ok=True)
            retry_image_path.write_bytes(_make_image_bytes(color=(190, 190, 190)))

            with database.SessionLocal() as session:
                retry_pet = database.Pet(
                    pet_id="pet-retry-target",
                    owner_id="owner-retry",
                    name="RetryCat",
                    species="cat",
                    breed="Mixed",
                    color="White",
                    photos=["/uploads/pets/retry.jpg"],
                    status="lost",
                    gallery_status="pending",
                    embedding_json=[0.02] * 512,
                )
                retry_clue = database.Clue(
                    clue_id="clue-retry-target",
                    uploader_id="helper-retry",
                    found_time="2026-04-21T12:00:00",
                    found_location="Shanghai",
                    image_url="/uploads/clues/retry.jpg",
                    process_status="pending",
                    retry_count=0,
                    created_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10),
                )
                session.add(retry_pet)
                session.add(retry_clue)
                session.commit()

            with patch.object(retry_worker.httpx, "AsyncClient", _FakeAsyncClient):
                _FakeAsyncClient.search_pet_id = "pet-retry-target"
                retry_result = asyncio.run(retry_worker.retry_once())

            with database.SessionLocal() as session:
                retried_pet = session.get(database.Pet, "pet-retry-target")
                retried_clue = session.get(database.Clue, "clue-retry-target")
                retry_matches = (
                    session.query(database.MatchResult)
                    .filter(database.MatchResult.clue_id == "clue-retry-target")
                    .all()
                )

            return {
                "register": pet_payload,
                "matches": matches_payload,
                "retry_result": retry_result,
                "retry_pet_status": retried_pet.gallery_status if retried_pet else None,
                "retry_clue_status": retried_clue.process_status if retried_clue else None,
                "retry_match_count": len(retry_matches),
            }
        finally:
            if database is not None:
                database.engine.dispose()
            env_context.__exit__(None, None, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the current PetFace platform")
    parser.add_argument("--skip-ai-health", action="store_true")
    parser.add_argument("--skip-backend-flow", action="store_true")
    args = parser.parse_args()

    results: dict[str, Any] = {}
    if not args.skip_ai_health:
        results["ai_health"] = run_ai_health()
    if not args.skip_backend_flow:
        results["backend_flow"] = run_mocked_backend_flow()

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
