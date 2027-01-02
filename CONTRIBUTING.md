# Contributing to CueShift

Run commands from the repository root. The main scripts stay at the top level. Use `python -m tests.test_free_counts` for individual test modules and `python -m tools.frozen_probe` with a batch path for the frozen-plan check.

For changes to the [Free16 comparison](docs/FREE16-RESULTS.zh-CN.md), run `python -m unittest tests.test_repository tests.test_free_counts tests.test_free_summary tests.test_dashboard tests.test_model_gateway tests.test_free_experiment` with Python 3.11. These offline tests check cohort selection, scoring and published tables using only the standard library. Run `python build_dashboard.py` after changing the published counts. Keep local episode files under `runs/`.

For simulation tests, start with Python 3.11, uv, Git and a working OpenGL context. Setup downloads the optional bridge source. Tests use scripted model replies and do not require credentials.

~~~sh
uv sync --locked
uv run --locked python setup_sky.py
uv run --locked python -m tests.test_sky
uv run --locked python -m tests.test_pair
uv run --locked python -m tests.test_pair_gateway
uv run --locked python -m tests.test_free_ablation
uv run --locked python -m tests.test_contrast
uv run --locked python run.py --tasks CueSteady CueSwitch --seeds 17
~~~

For a new task pair, change one condition, keep instructions and request budgets equal, and verify the initial physical state for both variants. Include one feasible controller and one counterexample that the scorer rejects. Document any assumptions about lights, cameras, contacts or thresholds. Check both the success path and premature termination.

For planner changes, test the observation allowlist and the cost of rejected commands and completion checks. Keep scoring fields, hidden state and variant IDs out of model requests. Review changes to the optional bridge pin against the upstream license and API.

Before submitting a pull request, describe the change, provide the commands you ran and identify any untested platform. Keep raw requests, model replies, private images, local paths, access keys and simulation output directories out of commits and public issues. If reporting results, separate simulator checks from model performance and provide task names, seeds, budgets, model/backend and failure counts.
