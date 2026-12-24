import numpy as np

from nl_plan_constraints import compile_program, parse
from nl_plan_constraints.demo import HORIZON, INSTRUCTIONS, SCENE, plan, render, rollout


def test_seeded_cem_reaches_the_goal_without_crossing_the_red_zone_when_constrained(tmp_path):
    baseline = plan(constrained=False)
    constrained = plan(constrained=True)
    score = compile_program(parse(INSTRUCTIONS), SCENE)
    assert baseline.shape == constrained.shape == (HORIZON, 2)
    assert not score(rollout(baseline)).feasible
    assert score(rollout(constrained)).feasible
    for actions in (baseline, constrained):
        path = rollout(actions)
        endpoint = [path["x"][-1], path["y"][-1]]
        assert np.linalg.norm(endpoint - np.asarray(SCENE["goal"].center)) < SCENE["goal"].radius
    assert np.min(np.hypot(rollout(baseline)["x"], rollout(baseline)["y"])) < 1
    output = tmp_path / "figures" / "trajectories.png"
    render(baseline, constrained, output)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
