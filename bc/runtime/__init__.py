"""Standalone closed-loop and shadow inference for the Isaac simulator."""
from .config import RuntimeConfig
from .inference import BCRuntime

__all__ = ['BCRuntime', 'RuntimeConfig']
