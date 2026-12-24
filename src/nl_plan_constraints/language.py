"""Parse and format a small, deterministic planning language."""

import math
import re
from difflib import get_close_matches
from typing import Literal

from .ir import Avoid, Bound, Clause, Program, Reach

_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?"
_NAME = r"[a-z][a-z0-9_-]*(?: [a-z][a-z0-9_-]*)*"
_CHANNELS: dict[str, Literal["speed", "x", "y"]] = {"speed": "speed", "x": "x", "y": "y"}
_EXAMPLES = (
    "stay out of the red zone",
    "keep speed below 0.5",
    "keep x above -1",
    "reach the goal within 30 steps",
    "avoid the box by at least 0.2",
    "never go left of x = -1",
)


class ParseError(ValueError):
    """An unsupported sentence, including the failing clause and a repair hint."""


def _fail(index: int, clause: str, reason: str, hint: str) -> ParseError:
    return ParseError(f"Clause {index} ({clause!r}): {reason}. Try {hint}.")


def _number(value: str, index: int, clause: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise _fail(index, clause, "number must be finite", "a smaller number such as 0.5")
    return number


def _step(value: str, index: int, clause: str) -> int:
    try:
        return int(value)
    except ValueError:
        raise _fail(index, clause, "step count is too large", "a count such as 30") from None


def _parse_base(base: str, index: int, clause: str) -> Bound | Avoid | Reach:
    if match := re.fullmatch(rf"keep (speed|x|y) (below|above) ({_NUMBER})", base):
        channel, relation, limit = match.groups()
        return Bound(
            _CHANNELS[channel],
            "upper" if relation == "below" else "lower",
            _number(limit, index, clause),
        )
    if match := re.fullmatch(rf"never go (left|right) of x\s*=\s*({_NUMBER})", base):
        direction, limit = match.groups()
        return Bound(
            "x", "lower" if direction == "left" else "upper", _number(limit, index, clause)
        )
    if match := re.fullmatch(rf"reach (?:the )?({_NAME}) within ([1-9][0-9]*) steps?", base):
        region, deadline = match.groups()
        return Reach(region, _step(deadline, index, clause))
    if match := re.fullmatch(rf"avoid (?:the )?({_NAME}) by at least ({_NUMBER})", base):
        region, value = match.groups()
        clearance = _number(value, index, clause)
        if clearance < 0:
            raise _fail(index, clause, "clearance cannot be negative", "'by at least 0.2'")
        return Avoid(region, clearance)
    if " by at least" not in base:
        if match := re.fullmatch(rf"(?:stay out of|avoid) (?:the )?({_NAME})", base):
            return Avoid(match[1])
    suggestions = get_close_matches(base, _EXAMPLES, n=1, cutoff=0.35)
    hint = repr(suggestions[0]) if suggestions else "'keep speed below 0.5'"
    raise _fail(index, clause, "unsupported constraint", hint)


def _parse_clause(clause: str, index: int) -> Clause:
    base, *modifiers = re.split(r" (?=after(?: |$)|unless(?: |$))", clause)
    constraint = _parse_base(base, index, clause)
    after_step = None
    unless_in = None
    for modifier in modifiers:
        if match := re.fullmatch(r"after step (0|[1-9][0-9]*)", modifier):
            if after_step is not None:
                raise _fail(index, clause, "duplicate 'after'", "one 'after step N' per clause")
            after_step = _step(match[1], index, clause)
        elif match := re.fullmatch(rf"unless in (?:the )?({_NAME})", modifier):
            if unless_in is not None:
                raise _fail(index, clause, "duplicate 'unless'", "one 'unless in NAME' per clause")
            unless_in = match[1]
        else:
            raise _fail(
                index,
                clause,
                f"unsupported modifier {modifier!r}",
                "'after step 5' or 'unless in the pit lane'",
            )
    return Clause(constraint, after_step, unless_in)


def parse(text: str) -> Program:
    """Parse a conjunction of controlled-English clauses; never guess their meaning."""
    normalized = " ".join(text.lower().split()).removesuffix(".").rstrip()
    parts = re.split(r"(?<!\S)and(?!\S)", normalized)
    return Program(tuple(_parse_clause(part.strip(), i) for i, part in enumerate(parts, 1)))


def _format_base(constraint: Bound | Avoid | Reach) -> str:
    if isinstance(constraint, Bound):
        relation = "below" if constraint.relation == "upper" else "above"
        return f"keep {constraint.channel} {relation} {constraint.limit}"
    if isinstance(constraint, Avoid):
        if constraint.clearance:
            return f"avoid the {constraint.region} by at least {constraint.clearance}"
        return f"stay out of the {constraint.region}"
    unit = "step" if constraint.deadline == 1 else "steps"
    return f"reach the {constraint.region} within {constraint.deadline} {unit}"


def _format_clause(clause: Clause) -> str:
    text = _format_base(clause.constraint)
    if clause.after_step is not None:
        text += f" after step {clause.after_step}"
    if clause.unless_in is not None:
        text += f" unless in the {clause.unless_in}"
    return text


def format_program(program: Program) -> str:
    """Render canonical English; parsing it reproduces the same IR."""
    return " and ".join(_format_clause(clause) for clause in program.clauses)
