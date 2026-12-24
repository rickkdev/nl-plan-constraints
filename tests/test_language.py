import pytest

from nl_plan_constraints.ir import Avoid, Bound, Clause, Program, Reach
from nl_plan_constraints.language import ParseError, format_program, parse


@pytest.mark.parametrize(
    ("sentence", "constraint"),
    [
        ("Stay out of the red zone.", Avoid("red zone")),
        ("Keep SPEED below .5", Bound("speed", "upper", 0.5)),
        ("reach the goal within 30 steps", Reach("goal", 30)),
        ("avoid the box by at least +2E-1", Avoid("box", 0.2)),
        ("never go left of x=-1", Bound("x", "lower", -1)),
        ("never go right of x = 2.", Bound("x", "upper", 2)),
        ("keep y above -1.5", Bound("y", "lower", -1.5)),
    ],
)
def test_parse_and_round_trip(sentence, constraint):
    program = parse(sentence)
    assert program == Program((Clause(constraint),))
    assert parse(format_program(program)) == program


def test_modifiers_bind_to_their_clause_and_are_formatted_in_canonical_order():
    program = parse(
        "keep speed below 0.5 unless in the pit lane after step 2 and reach goal within 1 step"
    )
    assert program == Program(
        (
            Clause(Bound("speed", "upper", 0.5), after_step=2, unless_in="pit lane"),
            Clause(Reach("goal", 1)),
        )
    )
    assert format_program(program) == (
        "keep speed below 0.5 after step 2 unless in the pit lane and reach the goal within 1 step"
    )
    assert parse(format_program(program)) == program


@pytest.mark.parametrize(
    ("sentence", "reason", "hint"),
    [
        ("", "Clause 1", "keep speed below 0.5"),
        ("keep speed belwo 0.5", "unsupported constraint", "keep speed below 0.5"),
        ("keep speed below 1e999", "number must be finite", "a smaller number"),
        ("avoid box by at least -0.2", "clearance cannot be negative", "by at least 0.2"),
        ("avoid the box by at least two", "unsupported constraint", "by at least 0.2"),
        ("keep x above 1 and reach goal soon", "Clause 2", "reach the goal within 30 steps"),
        ("avoid box after noon", "unsupported modifier", "after step 5"),
        ("avoid box after step 1 after step 0", "duplicate 'after'", "one 'after step N'"),
        ("avoid box unless in a unless in b", "duplicate 'unless'", "one 'unless in NAME'"),
        ("keep x above 1 and", "Clause 2", "keep speed below 0.5"),
        ("avoid box and and avoid goal", "Clause 2", "keep speed below 0.5"),
    ],
)
def test_errors_identify_the_clause_and_suggest_a_supported_form(sentence, reason, hint):
    with pytest.raises(ParseError) as exc:
        parse(sentence)
    assert reason in str(exc.value)
    assert "Try" in str(exc.value)
    assert hint in str(exc.value)
