"""A small CEM planner with exact 2D dynamics and an optional constraint scorer."""

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .compiler import Circle, compile_program
from .language import parse

START = np.array([-3.0, 0.0])
SCENE = {"red zone": Circle((0.0, 0.0), 1.0), "goal": Circle((3.0, 0.0), 0.25)}
INSTRUCTIONS = (
    "avoid the red zone by at least 0.15 and keep speed below 0.45"
    " and reach the goal within 24 steps"
)
HORIZON = 24


def rollout(actions: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    """Predict post-action positions when each action is a one-step displacement."""
    positions = START + actions.cumsum(axis=-2)
    return {
        "x": positions[..., 0],
        "y": positions[..., 1],
        "speed": np.linalg.norm(actions, axis=-1),
    }


def plan(*, constrained: bool, seed: int = 0) -> NDArray[np.float64]:
    """Return the best action sequence from a seeded cross-entropy search."""
    rng = np.random.default_rng(seed)
    goal = np.asarray(SCENE["goal"].center)
    mean = np.broadcast_to((goal - START) / HORIZON, (HORIZON, 2)).copy()
    spread = np.full_like(mean, 0.2)
    score = compile_program(parse(INSTRUCTIONS), SCENE) if constrained else None
    best = mean
    best_key = (True, np.inf)

    for _ in range(20):
        actions = np.clip(rng.normal(mean, spread, size=(512, HORIZON, 2)), -0.6, 0.6)
        actions[0] = mean
        predicted = rollout(actions)
        terminal = np.stack([predicted["x"][:, -1], predicted["y"][:, -1]], axis=-1)
        objective = np.square(terminal - goal).sum(axis=-1)
        objective += 0.05 * np.square(actions).sum(axis=(1, 2))
        infeasible = np.zeros(len(actions), dtype=bool)
        if score is not None:
            result = score(predicted)
            objective += 8 * result.cost
            infeasible = ~result.feasible
        rank = np.lexsort((objective, infeasible))
        first = rank[0]
        key = (bool(infeasible[first]), float(objective[first]))
        if key < best_key:
            best, best_key = actions[first], key
        elites = actions[rank[:64]]
        mean = elites.mean(axis=0)
        spread = np.maximum(elites.std(axis=0), 0.03)

    return best


def render(baseline: NDArray[np.float64], constrained: NDArray[np.float64], output: Path) -> None:
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle as CirclePatch

    figure = Figure(figsize=(8, 3.7), layout="constrained")
    ax = figure.subplots()
    red = SCENE["red zone"]
    goal = SCENE["goal"]
    ax.add_patch(CirclePatch(red.center, red.radius, color="#dc2626", alpha=0.24, label="Red zone"))
    ax.add_patch(
        CirclePatch(
            red.center,
            red.radius + 0.15,
            fill=False,
            edgecolor="#dc2626",
            linestyle=":",
            label="0.15 clearance",
        )
    )
    ax.add_patch(CirclePatch(goal.center, goal.radius, color="#16a34a", alpha=0.35, label="Goal"))
    for actions, name, color in (
        (baseline, "Without constraints", "#64748b"),
        (constrained, "With constraints", "#0369a1"),
    ):
        path = rollout(actions)
        ax.plot(
            np.r_[START[0], path["x"]],
            np.r_[START[1], path["y"]],
            ".-",
            color=color,
            linewidth=1.5,
            markersize=4,
            label=name,
        )
    ax.scatter(*START, c="#0f172a", s=28, zorder=4, label="Start")
    ax.set(title="Same planner, same model. Only the constraints change.", xlabel="x", ylabel="y")
    ax.set_aspect("equal")
    ax.margins(x=0.06, y=0.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=3, fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/trajectories.png"))
    args = parser.parse_args()

    baseline = plan(constrained=False, seed=args.seed)
    constrained = plan(constrained=True, seed=args.seed)
    score = compile_program(parse(INSTRUCTIONS), SCENE)
    print(f"Constraints: {INSTRUCTIONS}")
    for label, actions in (("Without constraints", baseline), ("With constraints", constrained)):
        result = score(rollout(actions))
        print(f"{label}: feasible={bool(result.feasible)}, violation cost={result.cost:.4f}")
    render(baseline, constrained, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
