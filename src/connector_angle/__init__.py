"""In-plane rotation estimation for circular connectors."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("connector-angle")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = ["__version__"]
