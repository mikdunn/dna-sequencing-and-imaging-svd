from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class CorruptionConfig:
    kind: str  # "gaussian" | "poisson_gaussian"
    params: dict[str, Any]


@dataclass(frozen=True)
class MethodConfig:
    method_id: str
    params: dict[str, Any]


@dataclass(frozen=True)
class RunConfig:
    dataset_id: str
    seed: int
    corruptions: list[CorruptionConfig]
    methods: list[MethodConfig]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
