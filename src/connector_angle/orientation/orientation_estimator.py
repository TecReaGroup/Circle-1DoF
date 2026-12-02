"""Estimate rim circle and in-plane rotation (1 DoF) of a circular part from a single image."""

import itertools
from dataclasses import dataclass

import numpy as np

from connector_angle.config import OrientationSettings
from connector_angle.orientation.circle_locator import Circle, locate_circle
from connector_angle.orientation.polar_signature import FeatureDirection, PolarSignature

CENTER_SEARCH_STEP_PX = 0.5


@dataclass(frozen=True, slots=True)
class OrientationEstimate:
    """Detected rim, the face pattern center the part rotates about, and its key feature."""

    circle: Circle
    face_center: tuple[float, float]
    feature: FeatureDirection


def estimate_orientation(gray_image: np.ndarray, settings: OrientationSettings) -> OrientationEstimate:
    """Detect the rim circle, center the face pattern, then find its key feature direction."""
    circle = locate_circle(gray_image)
    band_ratios = (settings.band_inner_ratio, settings.band_outer_ratio)

    # NOTE: under an oblique view the recessed face is not concentric with the rim, and the
    # face pattern is centered where its 1st angular harmonic vanishes
    offsets = np.arange(
        -settings.center_search_px,
        settings.center_search_px + CENTER_SEARCH_STEP_PX,
        CENTER_SEARCH_STEP_PX,
    )
    candidate_centers = [
        (circle.center[0] + offset_x, circle.center[1] + offset_y)
        for offset_x, offset_y in itertools.product(offsets, repeat=2)
    ]
    face_center = min(
        candidate_centers,
        key=lambda candidate: PolarSignature.from_image(
            gray_image, candidate, circle.radius, band_ratios
        ).eccentricity(),
    )
    signature = PolarSignature.from_image(gray_image, face_center, circle.radius, band_ratios)
    return OrientationEstimate(
        circle=circle,
        face_center=face_center,
        feature=signature.feature_direction(),
    )
