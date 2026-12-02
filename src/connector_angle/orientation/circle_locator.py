"""Locate the main circular rim of a part: radial symmetry voting, then ring edge fitting."""

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

EDGE_PERCENTILE = 80
VOTE_RADIUS_RATIOS = (0.15, 0.5)
EDGE_SIGMA = 1.0
VOTE_SIGMA = 2.0
RING_ANGLE_BINS = 360
RING_RADIUS_BINS = 128
RING_SEARCH_PX = 2.0
RING_SEARCH_STEP_PX = 0.5


@dataclass(frozen=True, slots=True)
class Circle:
    """Circle in image pixels."""

    center: tuple[float, float]
    radius: float


def locate_circle(gray_image: np.ndarray) -> Circle:
    """Find the strongest dark-inside / bright-outside circular rim, e.g. an insert opening."""
    smoothed = cv2.GaussianBlur(gray_image.astype(np.float32), (0, 0), EDGE_SIGMA)
    voted_center = _vote_center(smoothed)
    max_radius = min(gray_image.shape) / 2.0

    # Votes land on whole pixels; a small search for the strongest ring makes it sub-pixel
    offsets = np.arange(-RING_SEARCH_PX, RING_SEARCH_PX + RING_SEARCH_STEP_PX, RING_SEARCH_STEP_PX)
    fits = (
        _strongest_ring(smoothed, (voted_center[0] + offset_x, voted_center[1] + offset_y),
                        max_radius)
        for offset_x, offset_y in itertools.product(offsets, repeat=2)
    )
    _, best_circle = max(fits, key=lambda fit: fit[0])
    return best_circle


def _vote_center(smoothed: np.ndarray) -> tuple[float, float]:
    # Fast radial symmetry (Loy & Zelinsky): every strong edge votes along its gradient at
    # each candidate radius, concentric rims pile their votes up at the common center
    gradient_x = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0)
    gradient_y = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1)
    magnitude = np.hypot(gradient_x, gradient_y)

    edge_y, edge_x = np.nonzero(magnitude > np.percentile(magnitude, EDGE_PERCENTILE))
    weights = magnitude[edge_y, edge_x]
    unit_x = gradient_x[edge_y, edge_x] / weights
    unit_y = gradient_y[edge_y, edge_x] / weights

    height, width = smoothed.shape
    shortest_side = min(height, width)
    votes = np.zeros((height, width), np.float32)
    for radius in np.arange(*(ratio * shortest_side for ratio in VOTE_RADIUS_RATIOS)):
        for direction in (1.0, -1.0):
            vote_x = np.round(edge_x + direction * radius * unit_x).astype(int)
            vote_y = np.round(edge_y + direction * radius * unit_y).astype(int)
            inside = (vote_x >= 0) & (vote_x < width) & (vote_y >= 0) & (vote_y < height)
            np.add.at(votes, (vote_y[inside], vote_x[inside]), weights[inside])

    votes = cv2.GaussianBlur(votes, (0, 0), VOTE_SIGMA)
    center_y, center_x = np.unravel_index(int(np.argmax(votes)), votes.shape)
    return float(center_x), float(center_y)


def _strongest_ring(
    smoothed: np.ndarray, center: tuple[float, float], max_radius: float
) -> tuple[float, Circle]:
    polar = cv2.warpPolar(
        smoothed,
        (RING_RADIUS_BINS, RING_ANGLE_BINS),
        center,
        max_radius,
        cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR,
    )
    # Signed outward derivative averaged over all angles: only a full concentric
    # dark-to-bright rim scores high, partial arcs and texture cancel out
    ring_strength = np.diff(polar, axis=1).mean(axis=0)
    edge_index = int(np.argmax(ring_strength))
    radius = (edge_index + 1) * max_radius / RING_RADIUS_BINS
    return float(ring_strength[edge_index]), Circle(center=center, radius=radius)
