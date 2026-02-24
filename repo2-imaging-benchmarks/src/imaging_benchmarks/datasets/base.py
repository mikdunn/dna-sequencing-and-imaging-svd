from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from ..types import Sample


class Dataset(ABC):
    dataset_id: str

    @abstractmethod
    def index(self) -> Iterable[str]:
        """Return iterable of sample IDs."""

    @abstractmethod
    def load(self, sample_id: str) -> Sample:
        """Load a sample by ID."""
