from typing import Dict, Type

from .base import RLVRAlgorithm


_ALGORITHMS: Dict[str, Type[RLVRAlgorithm]] = {}


def register_algorithm(name: str):
    """Decorator for making an algorithm available to the experiment runner."""

    def decorator(algorithm_class: Type[RLVRAlgorithm]):
        if name in _ALGORITHMS:
            raise ValueError(f"Algorithm already registered: {name}")
        _ALGORITHMS[name] = algorithm_class
        return algorithm_class

    return decorator


def create_algorithm(name: str) -> RLVRAlgorithm:
    try:
        return _ALGORITHMS[name]()
    except KeyError as error:
        choices = ", ".join(sorted(_ALGORITHMS))
        raise ValueError(f"Unknown algorithm {name!r}. Available: {choices}") from error


def available_algorithms() -> tuple[str, ...]:
    return tuple(sorted(_ALGORITHMS))
