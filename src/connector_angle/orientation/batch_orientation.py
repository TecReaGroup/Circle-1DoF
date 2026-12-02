"""Estimate the orientation of every input image and write annotated previews plus a CSV."""

import csv
import logging
from pathlib import Path

import cv2
import numpy as np

from connector_angle.config import OrientationSettings
from connector_angle.orientation.annotation import render_estimate
from connector_angle.orientation.orientation_estimator import estimate_orientation

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
REPORT_FILE_NAME = "orientation_report.csv"
PREVIEW_SUFFIX = "_orientation.png"
REPORT_HEADER = (
    "image",
    "circle_x",
    "circle_y",
    "circle_radius",
    "face_x",
    "face_y",
    "angle_deg",
    "symmetry_order",
    "ambiguity",
)

logger = logging.getLogger(__name__)


def annotate_directory(settings: OrientationSettings) -> None:
    """Estimate every image under settings.input_dir independently."""
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        path for path in settings.input_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    logger.info("estimating %d images from %s", len(image_paths), settings.input_dir)

    report_path = settings.output_dir / REPORT_FILE_NAME
    with report_path.open("w", newline="", encoding="utf-8") as report_file:
        report = csv.writer(report_file)
        report.writerow(REPORT_HEADER)
        for image_path in image_paths:
            bgr_image = _read_bgr(image_path)
            estimate = estimate_orientation(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY), settings)
            circle, feature = estimate.circle, estimate.feature
            preview_path = settings.output_dir / f"{image_path.stem}{PREVIEW_SUFFIX}"
            cv2.imwrite(str(preview_path), render_estimate(bgr_image, estimate))
            report.writerow((
                image_path.name,
                f"{circle.center[0]:.2f}",
                f"{circle.center[1]:.2f}",
                f"{circle.radius:.2f}",
                f"{estimate.face_center[0]:.2f}",
                f"{estimate.face_center[1]:.2f}",
                f"{feature.angle:.2f}",
                feature.symmetry_order,
                f"{feature.ambiguity:.3f}",
            ))
            logger.info(
                "%s circle=(%.2f, %.2f) r=%.2f face=(%.2f, %.2f) angle=%.2f symmetry=%d "
                "ambiguity=%.3f",
                image_path.name,
                circle.center[0],
                circle.center[1],
                circle.radius,
                estimate.face_center[0],
                estimate.face_center[1],
                feature.angle,
                feature.symmetry_order,
                feature.ambiguity,
            )
    logger.info("report written to %s", report_path)


def _read_bgr(image_path: Path) -> np.ndarray:
    bgr_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise FileNotFoundError(f"cannot read image {image_path}")
    return bgr_image
