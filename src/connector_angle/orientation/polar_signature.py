"""Polar unwrapping of a circular part and the angular features measured on it.

Angles are in degrees, counter-clockwise as seen on screen, 0 deg pointing to image right.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

ANGLE_BINS = 720
RADIUS_BINS = 64
ANGLE_STEP_DEG = 360.0 / ANGLE_BINS
MAX_SYMMETRY_ORDER = 12
# Half width of the sector around each candidate in which symmetry-breaking energy is summed
CANDIDATE_SECTOR_HALF_DEG = 10.0


@dataclass(frozen=True, slots=True)
class FeatureDirection:
    """Direction of the key feature.

    Attributes:
        angle: CCW degrees in [0, 360)
        symmetry_order: n of the dominant n-fold pattern; the arrow is one of n candidates
        ambiguity: runner-up / winner symmetry-breaking score, near 1 means the candidates
            look alike and the chosen one is unreliable
    """

    angle: float
    symmetry_order: int
    ambiguity: float


@dataclass(frozen=True, slots=True)
class PolarSignature:
    """Polar band with per-radius mean removed; row i is the ray at i * ANGLE_STEP_DEG."""

    band: np.ndarray

    @classmethod
    def from_image(
        cls,
        gray_image: np.ndarray,
        center: tuple[float, float],
        radius: float,
        band_ratios: tuple[float, float],
    ) -> "PolarSignature":
        """Unwrap the ring [inner, outer] * radius around center."""
        polar = cv2.warpPolar(
            gray_image.astype(np.float32),
            (RADIUS_BINS, ANGLE_BINS),
            center,
            radius,
            cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR,
        )
        # warpPolar rows advance clockwise on screen (y axis points down), flip to CCW
        polar_ccw = np.roll(polar[::-1], 1, axis=0)
        inner, outer = (round(ratio * RADIUS_BINS) for ratio in band_ratios)
        band = polar_ccw[:, inner:outer]
        return cls(band=band - band.mean(axis=0, keepdims=True))

    def eccentricity(self) -> float:
        """Share of angular energy in the 1st harmonic, minimal when the center is right.

        Sampling a pattern off its true center adds a once-per-turn sinusoid to every ring,
        so this is the quantity to minimize when refining the center
        """
        power = np.abs(np.fft.rfft(self.band, axis=0)) ** 2
        return float(power[1].sum() / power[1:].sum())

    def feature_direction(self) -> FeatureDirection:
        """Point at the dark feature that breaks the pattern's dominant n-fold symmetry.

        The phase of the dominant harmonic of the darkness profile gives n equivalent
        candidates (arms, slots, pins); the one surrounded by the most energy left after
        removing the n-fold average is the key, marking or notch that makes it unique
        """
        darkness = -self.band.mean(axis=1)
        spectrum = np.fft.rfft(darkness)
        order = int(np.argmax(np.abs(spectrum[1 : MAX_SYMMETRY_ORDER + 1]))) + 1
        # rfft uses e^{-i k θ}, so darkness peaks where k θ = -arg
        first_peak = math.degrees(-np.angle(spectrum[order])) / order
        candidates = [(first_peak + k * 360.0 / order) % 360.0 for k in range(order)]

        symmetric_part = np.mean(
            [np.roll(self.band, k * ANGLE_BINS // order, axis=0) for k in range(order)], axis=0
        )
        asymmetry = ((self.band - symmetric_part) ** 2).sum(axis=1)
        half_width = round(CANDIDATE_SECTOR_HALF_DEG / ANGLE_STEP_DEG)
        sector = np.arange(-half_width, half_width + 1)
        scores = [
            asymmetry[(sector + round(angle / ANGLE_STEP_DEG)) % ANGLE_BINS].sum()
            for angle in candidates
        ]
        ranked = np.argsort(scores)[::-1]
        ambiguity = scores[ranked[1]] / scores[ranked[0]] if order > 1 else 0.0
        return FeatureDirection(
            angle=candidates[ranked[0]],
            symmetry_order=order,
            ambiguity=float(ambiguity),
        )
