import numpy as np
import pytest

from nl_plan_constraints import Circle, CompileError, compile_program, parse


def test_batched_bounds_are_inclusive_and_penalties_sum_over_time_and_clauses():
    score = compile_program(parse("keep speed below 0.5 and never go left of x = -1"))
    result = score(
        {
            "speed": [[[0.5, 0.4], [0.75, 0.9]]],
            "x": [[[-1, 0], [-1.25, 0]]],
        }
    )
    np.testing.assert_array_equal(result.feasible, [[True, False]])
    np.testing.assert_allclose(result.cost, [[0, 0.25**2 + 0.4**2 + 0.25**2]])


def test_avoid_clearance_measures_from_the_circle_boundary():
    score = compile_program(parse("avoid box by at least .25"), {"box": Circle((0, 0), 0.5)})
    result = score({"x": [[0.75], [0.625], [0]], "y": [[0], [0], [0]]})
    np.testing.assert_array_equal(result.feasible, [True, False, False])
    np.testing.assert_allclose(result.cost, [0, 0.125**2, 0.75**2])


def test_reach_uses_closest_eligible_step_and_ignores_later_hits():
    score = compile_program(parse("reach goal within 2 steps"), {"goal": Circle((0, 0), 0.25)})
    result = score({"x": [[2, 0.25, 2], [2, 1, 0]], "y": [[0, 0, 0], [0, 0, 0]]})
    np.testing.assert_array_equal(result.feasible, [True, False])
    np.testing.assert_allclose(result.cost, [0, 0.75**2])


def test_reach_deactivations_do_not_count_as_hits_and_no_eligible_step_costs_infinity():
    score = compile_program(
        parse("reach goal within 3 steps unless in pit after step 1"),
        {"goal": Circle((0, 0), 0.5), "pit": Circle((0, 0), 0.25)},
    )
    result = score(
        {
            "x": [[0.5, 0.25, 1], [1, 0.5, 1], [0.5, 0, 0]],
            "y": np.zeros((3, 3)),
        }
    )
    np.testing.assert_array_equal(result.feasible, [False, True, False])
    np.testing.assert_allclose(result.cost, [0.5**2, 0, np.inf])


def test_after_step_is_exclusive_and_unless_in_masks_only_the_qualified_clause():
    score = compile_program(
        parse("keep speed below .5 after step 1 unless in pit and keep y above 0"),
        {"pit": Circle((0, 0), 0.25)},
    )
    result = score({"x": [1, 0.25, 1], "y": [-0.5, 0, 0], "speed": [1, 1, 0.75]})
    assert result.feasible.shape == result.cost.shape == ()
    assert not result.feasible
    assert result.cost == 0.5**2 + 0.25**2


def test_short_horizon_reports_whether_it_contains_a_hit():
    score = compile_program(parse("reach goal within 30 steps"), {"goal": Circle((0, 0), 0)})
    assert score({"x": [0], "y": [0]}).feasible
    assert not score({"x": [1], "y": [0]}).feasible


def test_unknown_scene_region_names_point_to_the_clause_and_offer_lookalikes():
    with pytest.raises(CompileError, match=r"Clause 2: unknown region 'red zne'.*'red zone'"):
        compile_program(
            parse("keep x above 0 and avoid red zne"),
            {"red zone": Circle((0, 0), 1)},
        )


@pytest.mark.parametrize(
    ("rollout", "message"),
    [
        ({"x": [0]}, "Missing rollout channel 'y'"),
        ({"x": [0], "y": [[0]]}, "same shape"),
        ({"x": 0, "y": [0]}, "nonempty final time axis"),
        ({"x": [], "y": []}, "nonempty final time axis"),
        ({"x": [np.nan], "y": [0]}, "only finite values"),
    ],
)
def test_invalid_rollout_channels_fail_clearly(rollout, message):
    score = compile_program(parse("stay out of box"), {"box": Circle((0, 0), 1)})
    with pytest.raises(ValueError, match=message):
        score(rollout)
