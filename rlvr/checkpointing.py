from typing import Any


def enable_gradient_checkpointing(model: Any) -> None:
    """Enable checkpointing without requiring floating-point model inputs."""
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
