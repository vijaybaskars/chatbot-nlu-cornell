"""
Backward-compat shim so old imports like:
    from src.utils.logging import setup_logging
still work after renaming to logger.py.
"""
from .logger import (
    setup_logger as setup_logging,  # old name → new function
    setup_logger,
    get_experiment_logger,
    MetricsLogger,
)

__all__ = [
    "setup_logging",
    "setup_logger",
    "get_experiment_logger",
    "MetricsLogger",
]
