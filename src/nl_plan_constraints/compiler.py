"""Evaluate compiled constraints over the final (time) axis of NumPy arrays."""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from difflib import get_close_matches

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .ir import Avoid, Bound, Program, Reach


@dataclass(frozen=True)
class Circle:
    center: tuple[float, float]
    radius: float

    def __post_init__(self) -> None:
        x, y = self.center
        if not all(map(math.isfinite, (x, y, self.radius))) or self.radius < 0:
            raise ValueError("A circle needs a finite center and a finite, nonnegative radius")


@dataclass(frozen=True)
class Evaluation:
    cost: NDArray[np.float64]
    feasible: NDArray[np.bool_]


class CompileError(ValueError):
    """A constraint could not be bound to the supplied scene."""


def _resolve(name: str, regions: Mapping[str, Circle], index: int) -> Circle:
    if name in regions:
        return regions[name]
    suggestions = get_close_matches(name, sorted(regions), n=1)
    hint = f" Did you mean {suggestions[0]!r}?" if suggestions else ""
    if regions:
        hint += f" Known regions: {', '.join(sorted(regions))}."
    else:
        hint += " Provide named circles in the regions mapping."
    raise CompileError(f"Clause {index}: unknown region {name!r}.{hint}")


def _channel(rollouts: Mapping[str, ArrayLike], name: str) -> NDArray[np.float64]:
    if name not in rollouts:
        raise ValueError(f"Missing rollout channel {name!r}")
    values = np.asarray(rollouts[name], dtype=np.float64)
    if values.ndim == 0 or values.shape[-1] == 0:
        raise ValueError(f"Rollout channel {name!r} needs a nonempty final time axis")
    if not np.isfinite(values).all():
        raise ValueError(f"Rollout channel {name!r} must contain only finite values")
    return values


def _distance(channels: Mapping[str, NDArray[np.float64]], circle: Circle) -> NDArray[np.float64]:
    return np.hypot(channels["x"] - circle.center[0], channels["y"] - circle.center[1])


def compile_program(
    program: Program, regions: Mapping[str, Circle] | None = None
) -> Callable[[Mapping[str, ArrayLike]], Evaluation]:
    """Bind scene names once and return a scorer with one result per rollout."""
    if not program.clauses:
        raise CompileError("A program must contain at least one clause")
    scene = {} if regions is None else regions
    required = set()
    compiled = []
    for index, clause in enumerate(program.clauses, 1):
        constraint = clause.constraint
        region = None
        exception = None
        if isinstance(constraint, Bound):
            required.add(constraint.channel)
        else:
            required.update(("x", "y"))
            region = _resolve(constraint.region, scene, index)
        if clause.unless_in is not None:
            required.update(("x", "y"))
            exception = _resolve(clause.unless_in, scene, index)
        compiled.append((constraint, clause.after_step, region, exception))

    def score(rollouts: Mapping[str, ArrayLike]) -> Evaluation:
        channels = {name: _channel(rollouts, name) for name in sorted(required)}
        shape = next(iter(channels.values())).shape
        if any(values.shape != shape for values in channels.values()):
            raise ValueError("All required rollout channels must have the same shape")
        horizon = shape[-1]
        steps = np.arange(1, horizon + 1)
        cost = np.zeros(shape[:-1])
        feasible = np.ones(shape[:-1], dtype=bool)

        for constraint, after, region, exception in compiled:
            active = steps > min(after, horizon) if after is not None else True
            if exception is not None:
                active = active & (_distance(channels, exception) > exception.radius)

            if isinstance(constraint, Bound):
                values = channels[constraint.channel]
                excess = (
                    values - constraint.limit
                    if constraint.relation == "upper"
                    else constraint.limit - values
                )
            else:
                assert region is not None
                distance = _distance(channels, region)
                if isinstance(constraint, Reach):
                    eligible = active & (steps <= min(constraint.deadline, horizon))
                    closest = np.where(eligible, distance - region.radius, np.inf).min(axis=-1)
                    cost += np.square(np.maximum(closest, 0))
                    feasible &= closest <= 0
                    continue
                assert isinstance(constraint, Avoid)
                excess = region.radius + constraint.clearance - distance

            violation = np.where(active, np.maximum(excess, 0), 0)
            cost += np.square(violation).sum(axis=-1)
            feasible &= (violation == 0).all(axis=-1)

        return Evaluation(cost, feasible)

    return score
