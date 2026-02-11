"""Task registry for unified training interface."""

from typing import Dict, Type

TASK_REGISTRY: Dict[str, Type] = {}


def register_task(name: str):
    """Decorator to register a task trainer."""
    def decorator(cls):
        TASK_REGISTRY[name] = cls
        return cls
    return decorator


def get_task(name: str):
    """Get a registered task trainer by name."""
    if name not in TASK_REGISTRY:
        available = list(TASK_REGISTRY.keys())
        raise ValueError(f"Task '{name}' not found. Available: {available}")
    return TASK_REGISTRY[name]

