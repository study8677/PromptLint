from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from promptlint.core.types import ModelSpec


@dataclass(frozen=True)
class ModelLadder:
    """Ordered ladder of models from large to small (higher tier -> larger)."""

    name: str
    models: Sequence[ModelSpec]

    def ordered(self) -> Sequence[ModelSpec]:
        return sorted(self.models, key=lambda model: model.tier, reverse=True)
