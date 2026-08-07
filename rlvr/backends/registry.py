from typing import Dict, Type

from .base import TrainingBackend


_BACKENDS: Dict[str, Type[TrainingBackend]] = {}


def register_backend(name: str):
    def decorator(backend_class: Type[TrainingBackend]):
        if name in _BACKENDS:
            raise ValueError(f"Backend already registered: {name}")
        _BACKENDS[name] = backend_class
        return backend_class

    return decorator


def create_backend(name: str) -> TrainingBackend:
    try:
        return _BACKENDS[name]()
    except KeyError as error:
        choices = ", ".join(sorted(_BACKENDS))
        raise ValueError(f"Unknown backend {name!r}. Available: {choices}") from error


def available_backends() -> tuple[str, ...]:
    return tuple(sorted(_BACKENDS))
