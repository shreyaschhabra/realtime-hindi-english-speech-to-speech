"""Providers.

A provider module (for example ``scripts/llm_provider.py``) is loaded by file path so no HTTP client or model library is imported by this package.
"""
from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sdg.config import LoadedConfig
from sdg.models import LLMClient
from sdg.validation import Embedder


class ProviderError(Exception):
    """The run cannot start or did not finish; the message says what to do."""


@dataclass(frozen=True)
class Providers:
    """What a provider module returns: the LLM client, the embedder, and optionally a line of cost or usage."""

    llm: LLMClient
    embedder: Embedder
    summary: Callable[[], str] | None = None
    speaker: object | None = None


ProviderFactory = Callable[[LoadedConfig], Providers]


def load_provider_factory(spec: str) -> ProviderFactory:
    """``path/to/module.py:function``. The function takes the loaded config and returns :class:`Providers`."""
    path, sep, name = spec.rpartition(":")
    if not sep or not path or not name:
        raise ProviderError(f"provider must look like path/to/module.py:function, got {spec!r}")
    file = Path(path)
    if not file.is_file():
        raise ProviderError(f"provider module not found: {file}")
    module_spec = importlib.util.spec_from_file_location(f"sdg_provider_{file.stem}", file)
    if module_spec is None or module_spec.loader is None:
        raise ProviderError(f"cannot load provider module {file}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    factory = getattr(module, name, None)
    if not callable(factory):
        raise ProviderError(f"{file} has no function {name!r}")
    return factory
