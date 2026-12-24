"""The typed representation shared by the parser, formatter, and compiler."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Bound:
    channel: Literal["speed", "x", "y"]
    relation: Literal["upper", "lower"]
    limit: float


@dataclass(frozen=True)
class Avoid:
    region: str
    clearance: float = 0.0


@dataclass(frozen=True)
class Reach:
    region: str
    deadline: int


@dataclass(frozen=True)
class Clause:
    constraint: Bound | Avoid | Reach
    after_step: int | None = None
    unless_in: str | None = None


@dataclass(frozen=True)
class Program:
    clauses: tuple[Clause, ...]
