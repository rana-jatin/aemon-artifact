"""aemon-eval-harness CLI.

Runs both evaluation families and applies the self-grading checks. The exit code
is the contract: 0 means "the eval still discriminates", nonzero means it can no
longer detect the value of reading feedback — an eval that cannot tell an agent
which learns from one which doesn't must fail CI, not quietly report numbers.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from harness.agents.base import RESPONSE_MAX_TOKENS
from harness.agents.llm_agent import IterativeLLMAgent
from harness.agents.mock_llm import MockLLM
from harness.agents.oneshot import OneShotLLMAgent
from harness.agents.search_baselines import CoordinateAscent, RandomSearch
from harness.environments.code_task import load_tasks
from harness.runner import run_code_family, run_synthetic_family

DEFAULT_MODEL = "gpt-5-nano-2025-08-07"

# USD per million tokens (input, output), for the pre-run cost bound only.
# Approximate published rates — reconfirm against current OpenAI pricing before
# relying on this for real budgeting.
_PRICE_PER_MTOK = {
    "gpt-5": (1.25, 10.0),
    "gpt-5-mini": (0.25, 2.0),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-nano-2025-08-07": (0.05, 0.40),
}


def _load_openai_key_from_dotenv() -> None:
    """Populate OPENAI_API_KEY from .env if it is not already exported.

    This keeps the script self-contained and avoids requiring users to export
    env vars manually when they already keep secrets in a local .env file.
    """
    if os.environ.get("OPENAI_API_KEY"):
        return

    dotenv_path = Path(".env")
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        if key.strip() != "OPENAI_API_KEY":
            continue

        value = value.strip().strip('"').strip("'")
        if value:
            os.environ["OPENAI_API_KEY"] = value
        return


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}"


def print_leaderboard(title: str, table: dict[str, dict]) -> None:
    print(f"\n== {title} ==")
    metric_names = list(next(iter(table.values())))
    name_width = max(len(name) for name in table)
    widths = [max(len(m), 7) for m in metric_names]
    print(" " * name_width + "  " + "  ".join(m.rjust(w) for m, w in zip(metric_names, widths)))
    for name, row in table.items():
        cells = "  ".join(_fmt(row[m]).rjust(w) for m, w in zip(metric_names, widths))
        print(name.ljust(name_width) + "  " + cells)


def print_curves(curves: dict[str, list[float]]) -> None:
    """improvement_curve: mean hidden pass-rate at each successive candidate."""
    print("\n== Improvement curve (mean hidden pass-rate by candidate) ==")
    name_width = max(len(name) for name in curves)
    for name, curve in curves.items():
        points = "  ".join(f"{i + 1}:{value:.3f}" for i, value in enumerate(curve))
        print(f"{name.ljust(name_width)}  {points or '(no candidates)'}")


def synthetic_self_check(table: dict[str, dict]) -> list[str]:
    """The eval must separate 'reads feedback' from 'samples blindly'.

    Strict inequalities on both solve rate and regret: a tie means the
    landscape, noise, or budget has drifted to where learning no longer pays,
    and every number the harness prints would be meaningless.
    """
    learner = table[CoordinateAscent.name]
    blind = table[RandomSearch.name]
    failures = []
    if not learner["solve_rate"] > blind["solve_rate"]:
        failures.append(
            f"synthetic: coordinate_ascent solve_rate ({_fmt(learner['solve_rate'])}) "
            f"not above random_search ({_fmt(blind['solve_rate'])})"
        )
    if not learner["normalized_regret"] < blind["normalized_regret"]:
        failures.append(
            f"synthetic: coordinate_ascent regret ({_fmt(learner['normalized_regret'])}) "
            f"not below random_search ({_fmt(blind['normalized_regret'])})"
        )
    return failures


def code_self_check(table: dict[str, dict]) -> list[str]:
    """The iterative agent must beat the one-shot agent on the hidden suite.

    Same model, same spec, same grading — the loop is the only difference. If
    this gap vanishes, the harness is not measuring the long-horizon loop and
    its headline number means nothing.
    """
    iterative = table[IterativeLLMAgent.name]
    oneshot = table[OneShotLLMAgent.name]
    if not iterative["hidden_solve_rate"] > oneshot["hidden_solve_rate"]:
        return [
            f"code: {IterativeLLMAgent.name} hidden_solve_rate "
            f"({_fmt(iterative['hidden_solve_rate'])}) not above {OneShotLLMAgent.name} "
            f"({_fmt(oneshot['hidden_solve_rate'])})"
        ]
    return []


def build_client_factory(dry_run: bool, model: str):
    """Return client_for_task(task) -> client.

    This is the only place the real and mock paths diverge; both agent loops
    are byte-identical downstream.
    """
    if dry_run:
        # Fresh scripted client per attempt, so call counters can't leak
        # between tasks and every dry run is reproducible.
        return MockLLM
    _load_openai_key_from_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set. Export it for a real run, or use --dry-run "
            "(offline, free, deterministic)."
        )
    try:
        import openai  # imported lazily so --dry-run needs no install at all
    except ImportError as exc:
        raise SystemExit("The openai package is required for real runs: pip install openai") from exc
    client = openai.OpenAI()
    return lambda _task: client


def print_cost_estimate(model: str, n_tasks: int, max_tokens: int) -> None:
    """Worst-case bound, priced at the OUTPUT rate so it cannot understate.

    The iterative agent is capped by its token budget; the one-shot agent makes
    a single bounded call. Real spend is well below this because most tokens are
    input, which costs several times less.
    """
    worst_case = n_tasks * (max_tokens + 2 * RESPONSE_MAX_TOKENS)
    known = model in _PRICE_PER_MTOK
    _, output_rate = _PRICE_PER_MTOK.get(model, _PRICE_PER_MTOK[DEFAULT_MODEL])
    note = "" if known else f" (unlisted model; priced as {DEFAULT_MODEL})"
    print(
        f"\nCost bound: <= {worst_case:,} tokens across {n_tasks} task(s); "
        f"at ${output_rate:.2f}/MTok output that is <= ${worst_case / 1e6 * output_rate:.2f}{note}.\n"
        "Actual cost will be lower — input tokens are billed at a fraction of that rate."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="use the deterministic mock LLM: no API calls, no cost. What CI runs.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"model id (default {DEFAULT_MODEL})")
    parser.add_argument("--max-iters", type=int, default=6, help="tool-use turns per task")
    parser.add_argument(
        "--max-tokens", type=int, default=60_000, help="token budget per task for the iterative agent"
    )
    parser.add_argument("--tasks", default=None, help="comma-separated task subset (default: all)")
    parser.add_argument("--seeds", type=int, default=20, help="synthetic episodes per agent")
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    if args.max_iters < 1:
        parser.error("--max-iters must be >= 1")

    task_names = args.tasks.split(",") if args.tasks else None
    try:
        tasks = load_tasks(task_names)
    except ValueError as exc:
        parser.error(str(exc))  # a typo in --tasks is user error, not a traceback

    # Log the run's parameters: reproducing a number requires knowing these.
    # Sampling is left at the API default and not overridden anywhere.
    mode = "dry-run (mock LLM)" if args.dry_run else f"live API, model={args.model}"
    print(f"aemon-eval-harness | {mode} | temperature: unset (API default)")
    print(
        f"tasks={[t.name for t in tasks]} max_iters={args.max_iters} "
        f"max_tokens={args.max_tokens} seeds={args.seeds}"
    )
    if not args.dry_run:
        print_cost_estimate(args.model, len(tasks), args.max_tokens)

    # Resolve the client before running anything: a missing API key should fail
    # immediately, not after the user has waited through the synthetic family.
    client_factory = build_client_factory(args.dry_run, args.model)

    synthetic_table = run_synthetic_family([RandomSearch, CoordinateAscent], range(args.seeds))
    print_leaderboard("Synthetic family (budgeted optimization)", synthetic_table)

    agents = [
        IterativeLLMAgent(client_factory, args.model, args.max_iters, args.max_tokens),
        OneShotLLMAgent(client_factory, args.model),
    ]
    code_table, curves = run_code_family(agents, tasks)
    print_leaderboard("Code family (iterative solve under a trusted verifier)", code_table)
    print_curves(curves)

    # Printed with its context: the gap is only evidence of overfitting when
    # the agent was actually passing the visible tests it was fitting to.
    print("\nHeadline overfitting signal (public_hidden_gap, higher = more overfit):")
    for name, row in code_table.items():
        print(
            f"  {name}: {_fmt(row['public_hidden_gap'])} "
            f"(at public_pass_rate {_fmt(row['public_pass_rate'])})"
        )

    failures = synthetic_self_check(synthetic_table) + code_self_check(code_table)
    if failures:
        print("\nSELF-CHECK FAILED — this eval can no longer be trusted:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nSELF-CHECK PASSED: feedback-reading agents beat their feedback-blind counterparts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Commit: harmless comment in run_eval
