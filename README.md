# Plain-English constraints for planning

Give a world-model planner a rule like “avoid the red zone by at least 0.15
and reach the goal within 24 steps.” A handwritten parser turns the sentence
into a typed program; the compiler turns that program into a NumPy scorer.
There's no LLM, model download, or network call at runtime.

## Quickstart

From a clone with Python 3.10+ (use a virtual environment):

```sh
python -m pip install -e '.[demo]' && python -m nl_plan_constraints.demo
```

The demo runs the same cross-entropy method (CEM) planner twice with a tiny,
exact 2D model. The unconstrained run takes a shortcut through the red zone;
the constrained run searches for a route that clears it. It prints both
scores and saves `runs/trajectories.png`. Use `--seed` and `--output` to try
other runs or choose a file. The core library installs without Matplotlib
via `python -m pip install -e .`.

![Two CEM plans from the same start to the same goal: the baseline crosses the red zone, and the constrained plan takes a detour around its clearance boundary.](docs/trajectories.png)

## What you can say

| Form | Meaning |
| --- | --- |
| `keep speed below 0.5` | Speed ≤ 0.5 at every active step. Use `speed`, `x`, or `y` with `below` or `above`; limits include equality. |
| `never go left of x = -1` | Shorthand for `keep x above -1`. Use `right` for the upper bound. |
| `stay out of the red zone` | Never go inside the red zone's circle at an active step. Touching the boundary is allowed. |
| `avoid the box by at least 0.2` | Stay at least 0.2 units outside the named circle's boundary. The clearance phrase is optional. |
| `reach the goal within 30 steps` | Be inside or on the goal at least once at an active step numbered 1 through 30. You need not stay there. |
| `... after step 5` | Apply only from step 6 onward. Step 0 means no delay. |
| `... unless in the pit lane` | Skip steps where the position is inside or on the named circle. |

Join clauses with `and`. Each clause can have one `after` and one `unless`
modifier, in either order, applying only to that clause. Input is
case-insensitive, and a final period is optional. Region names are words
starting with letters and can contain digits, underscores, or hyphens;
`and`, `after`, and `unless` are reserved, and `by at least` introduces
clearance. Supply the names in lowercase in the scene mapping. A name such as
“box” is just a label; this version only implements circular regions.

Unsupported sentences raise `ParseError`, with the failing clause and a
suggested form. Unknown scene names raise `CompileError`. To show which
meaning the parser accepted, use `format_program(program)`: parsing its
canonical English yields the same IR.

## Plug into a planning loop

```python
from nl_plan_constraints import Circle, compile_program, parse

program = parse("avoid the red zone by at least 0.2 and reach the goal within 3 steps")
score = compile_program(
    program,
    {"red zone": Circle((0.0, 0.0), 0.5), "goal": Circle((2.0, 0.0), 0.25)},
)

# Two candidate rollouts, each with three predicted post-action states.
result = score(
    {
        "x": [[-1.0, 0.0, 2.0], [-1.0, 0.0, 2.0]],
        "y": [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
    }
)
print(result.feasible)  # [False  True]
print(result.cost)  # [0.49 0.  ]
```

Generate candidate actions and predict a rollout for each one. If your
world model predicts JEPA latents, use a task-specific readout or decoder
to get meaningful `x`, `y`, or `speed` channels; arbitrary latent axes
don't have these meanings. Pass the required channels as arrays of equal
shape `(..., horizon)`, with time on the last axis. The first prediction
is step 1; don't include the initial state. The scorer returns one cost
and one feasibility flag per rollout. Reject infeasible candidates, rank
feasible ones first, or add the penalty to your existing objective.

Bounds and avoidance sum squared violations at active steps. Reaching uses
the squared distance outside the target at the closest eligible step. If
there are no eligible steps, reaching costs infinity and is infeasible.
A short horizon only scores what is predicted: without a visible hit,
reach is infeasible over that horizon, not necessarily impossible in the
world. When replanning, account for elapsed steps and goals already reached.
The costs are piecewise differentiable where the active sets and minimizing
step are fixed; this NumPy implementation doesn't provide autodiff.

This is a teaching project. It checks sampled predictions, not continuous
motion between samples or the real world's response. Feasibility is not
a safety guarantee, especially with a learned model.

## Read the implementation

- [`language.py`](src/nl_plan_constraints/language.py): match and format the controlled grammar.
- [`ir.py`](src/nl_plan_constraints/ir.py): inspectable dataclasses for clauses and modifiers.
- [`compiler.py`](src/nl_plan_constraints/compiler.py): bind scene names once and score batches.
- [`demo.py`](src/nl_plan_constraints/demo.py): compare plans with an exact model; no training required.

```sh
python -m pip install -e '.[dev]' && python -m pytest
```

[MIT License](LICENSE).
