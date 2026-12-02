"""Render an orientation estimate onto the source image."""

import math

import cv2
import numpy as np

from connector_angle.orientation.orientation_estimator import OrientationEstimate

# Source images are ~90 px wide, upscale so the overlay text stays legible
PREVIEW_SCALE = 6
CIRCLE_COLOR = (255, 200, 0)
ARROW_COLOR = (255, 0, 255)
TEXT_COLOR = (0, 255, 255)
TEXT_SHADOW_COLOR = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
LINE_HEIGHT = 22


def render_estimate(bgr_image: np.ndarray, estimate: OrientationEstimate) -> np.ndarray:
    """Return an upscaled copy with the rim circle, face center and feature arrow drawn."""
    preview = cv2.resize(
        bgr_image, None, fx=PREVIEW_SCALE, fy=PREVIEW_SCALE, interpolation=cv2.INTER_CUBIC
    )
    circle, feature = estimate.circle, estimate.feature
    circle_center = _scaled(circle.center)
    face_center = _scaled(estimate.face_center)
    radius = circle.radius * PREVIEW_SCALE

    cv2.circle(preview, _pixel(circle_center), round(radius), CIRCLE_COLOR, 2, cv2.LINE_AA)
    cv2.drawMarker(preview, _pixel(circle_center), CIRCLE_COLOR, cv2.MARKER_CROSS, 14, 2)
    cv2.drawMarker(preview, _pixel(face_center), ARROW_COLOR, cv2.MARKER_TILTED_CROSS, 14, 2)
    cv2.arrowedLine(
        preview,
        _pixel(face_center),
        _ray_end(face_center, radius, feature.angle),
        ARROW_COLOR,
        3,
        cv2.LINE_AA,
        tipLength=0.15,
    )

    lines = (
        f"angle {feature.angle:7.2f} deg",
        f"circle ({circle.center[0]:.1f}, {circle.center[1]:.1f}) r {circle.radius:.1f}",
        f"face ({estimate.face_center[0]:.1f}, {estimate.face_center[1]:.1f})",
        f"symmetry {feature.symmetry_order}  ambiguity {feature.ambiguity:.2f}",
    )
    for line_index, text in enumerate(lines):
        origin = (8, LINE_HEIGHT * (line_index + 1))
        cv2.putText(preview, text, origin, FONT, FONT_SCALE, TEXT_SHADOW_COLOR, 3, cv2.LINE_AA)
        cv2.putText(preview, text, origin, FONT, FONT_SCALE, TEXT_COLOR, 1, cv2.LINE_AA)
    return preview


def _scaled(point: tuple[float, float]) -> tuple[float, float]:
    return point[0] * PREVIEW_SCALE, point[1] * PREVIEW_SCALE


def _ray_end(center: tuple[float, float], length: float, angle_deg: float) -> tuple[int, int]:
    # CCW on screen means negative y in image coordinates
    angle = math.radians(angle_deg)
    return _pixel((center[0] + length * math.cos(angle), center[1] - length * math.sin(angle)))


def _pixel(point: tuple[float, float]) -> tuple[int, int]:
    return round(point[0]), round(point[1])
