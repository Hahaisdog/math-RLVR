from .base import BackendResult, TrainingBackend
from .registry import available_backends, create_backend, register_backend

# Register built-in backends. The TRL module delays importing the optional
# package until the backend is actually selected.
from .native import NativeTrainingBackend
from .trl import TRLTrainingBackend

__all__ = [
    "BackendResult",
    "TrainingBackend",
    "NativeTrainingBackend",
    "TRLTrainingBackend",
    "available_backends",
    "create_backend",
    "register_backend",
]
