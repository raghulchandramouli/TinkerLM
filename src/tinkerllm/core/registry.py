"""Optional dataclass-to-module registry. Direct nn.Module injection always works."""

from collections.abc import Callable
from dataclasses import is_dataclass
from typing import Any

from torch import nn

_REGISTRY: dict[type, Callable[[Any], nn.Module]] = {}


def register(config_cls: type):
    """Decorator: map a dataclass config type to a module class or builder callable."""
    if not isinstance(config_cls, type) or not is_dataclass(config_cls):
        raise TypeError(f"register expects a dataclass type, got {config_cls!r}")

    def deco(target: Callable[[Any], nn.Module]) -> Callable[[Any], nn.Module]:
        if config_cls in _REGISTRY:
            raise ValueError(f"config {config_cls.__name__!r} is already registered")
        _REGISTRY[config_cls] = target
        return target

    return deco


def build_from_config(config_or_module: Any) -> nn.Module:
    """Resolve a registered dataclass config to an nn.Module, or pass through an nn.Module."""
    if isinstance(config_or_module, nn.Module):
        return config_or_module
    config_cls = type(config_or_module)
    if config_cls not in _REGISTRY:
        available = sorted(cls.__name__ for cls in _REGISTRY)
        raise KeyError(f"unregistered config {config_cls.__name__!r}; available: {available}")
    return _REGISTRY[config_cls](config_or_module)


def list_registered_configs() -> list[str]:
    return sorted(cls.__name__ for cls in _REGISTRY)
