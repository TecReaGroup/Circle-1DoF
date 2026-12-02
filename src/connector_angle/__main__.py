"""Allow the package to run with ``python -m connector_angle``."""

from connector_angle.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
