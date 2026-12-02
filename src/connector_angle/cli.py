"""Command-line entry point."""

import argparse
from collections.abc import Sequence

from connector_angle import __version__
from connector_angle.config import Settings
from connector_angle.logging import configure_logging, perf_timer
from connector_angle.orientation.batch_orientation import annotate_directory


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(prog="connector-angle")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Estimate the rotation of every image in the configured input directory."""
    parser = build_parser()
    parser.parse_args(argv)

    settings = Settings.from_env()
    logger = configure_logging(settings.log_level)
    logger.info("application_started environment=%s", settings.environment)
    with perf_timer(logger, "orientation_estimation"):
        annotate_directory(settings.orientation)
    return 0
