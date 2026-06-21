"""Notification hooks for owner alerts and audit-friendly logging."""

from __future__ import annotations

import logging
from typing import Any


logger = logging.getLogger("petface.notifications")


def send_wechat_notify(owner_id: str, candidate: dict[str, Any], found_location: str) -> dict[str, Any]:
    payload = {
        "owner_id": owner_id,
        "pet_id": candidate.get("pet_id"),
        "similarity": candidate.get("similarity"),
        "found_location": found_location,
        "status": "queued",
    }
    logger.info("Simulated owner notification: %s", payload)
    return payload
