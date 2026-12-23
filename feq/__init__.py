"""FEQ — Framework, Engine & Quantized Packaging (by TheAiCollective.art — Autonomous Recycled Tech)."""

from ._build import ensure_built, find_bin
from .autotune import probe_hardware, recommend_config
from .model import Model
from . import quantize
from .server import create_server, serve

__version__ = "4.5.1"
__author__ = "TheAiCollective.art (Autonomous Recycled Tech)"
__url__ = "https://github.com/DannyB-bit/Framework-Engine-Quantized"

autotune = recommend_config

__all__ = [
    "__version__",
    "__author__",
    "__url__",
    "Model",
    "autotune",
    "create_server",
    "ensure_built",
    "find_bin",
    "probe_hardware",
    "quantize",
    "recommend_config",
    "serve",
]
