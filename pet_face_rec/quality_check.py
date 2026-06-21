"""Image quality checks for uploaded pet photos."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from configs.config import (
    QUALITY_MAX_BRIGHTNESS,
    QUALITY_MIN_BRIGHTNESS,
    QUALITY_MIN_CLARITY,
    QUALITY_MIN_CONTRAST,
    QUALITY_MIN_EDGE,
)


def _to_bgr_array(image: Image.Image) -> np.ndarray:
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def check_image_quality(image: Image.Image) -> dict[str, Any]:
    suggestions: list[str] = []
    image_bgr = _to_bgr_array(image)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    if min(height, width) < QUALITY_MIN_EDGE:
        suggestions.append("图像分辨率太低，请靠近拍摄或提高相机分辨率。")
        return {
            "is_valid": False,
            "score": 0.0,
            "details": {
                "clarity": 0.0,
                "brightness": float(gray.mean()),
                "contrast": float(gray.std()),
                "edge": min(height, width),
            },
            "suggestions": suggestions,
        }

    clarity = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    if clarity < QUALITY_MIN_CLARITY:
        suggestions.append("图像模糊，请保持猫脸清晰并稳定手机后重拍。")
    if brightness < QUALITY_MIN_BRIGHTNESS:
        suggestions.append("光线不足，请在更明亮的环境中拍摄。")
    elif brightness > QUALITY_MAX_BRIGHTNESS:
        suggestions.append("图像过曝，请避免强光直射。")
    if contrast < QUALITY_MIN_CONTRAST:
        suggestions.append("图像对比度太低，请调整角度或背景。")

    clarity_score = min(clarity / 300.0, 1.0)
    if brightness < QUALITY_MIN_BRIGHTNESS:
        brightness_score = max(brightness / QUALITY_MIN_BRIGHTNESS, 0.0)
    elif brightness > QUALITY_MAX_BRIGHTNESS:
        brightness_score = max((255.0 - brightness) / 35.0, 0.0)
    else:
        brightness_score = 1.0
    contrast_score = min(contrast / 60.0, 1.0)

    final_score = round(
        clarity_score * 0.5 + brightness_score * 0.3 + contrast_score * 0.2, 3
    )

    is_valid = (
        clarity >= QUALITY_MIN_CLARITY
        and QUALITY_MIN_BRIGHTNESS <= brightness <= QUALITY_MAX_BRIGHTNESS
        and contrast >= QUALITY_MIN_CONTRAST
    )

    return {
        "is_valid": is_valid,
        "score": final_score,
        "details": {
            "clarity": round(clarity, 2),
            "brightness": round(brightness, 2),
            "contrast": round(contrast, 2),
            "edge": min(height, width),
        },
        "suggestions": suggestions,
    }
