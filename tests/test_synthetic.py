"""The synthetic family must keep discriminating, and must measure honestly.

The discrimination test is the same assertion run_eval.py enforces in CI. It
lives here too so a change to the landscape, the noise level, or the budget
fails at `pytest` time with a clear name rather than as a leaderboard surprise.
"""

from __future__ import annotations

from harness.agents.search_baselines import CoordinateAscent, RandomSearch
from harness.environments.synthetic import BUDGET, N_KNOBS, N_VALUES, run_episode
from harness.metrics import synthetic_metrics
from harness.runner import run_synthetic_family
from run_eval import synthetic_self_check

SEEDS = range(20)


def test_feedback_reading_agent_beats_blind_search():
    table = run_synthetic_family([RandomSearch, CoordinateAscent], SEEDS)
    learner, blind = table[CoordinateAscent.name], table[RandomSearch.name]
    assert learner["solve_rate"] > blind["solve_rate"]
    assert learner["normalized_regret"] < blind["normalized_regret"]


def test_self_check_passes_on_the_real_baselines():
    table = run_synthetic_family([RandomSearch, CoordinateAscent], SEEDS)
    assert synthetic_self_check(table) == []


def test_self_check_fails_when_the_learner_is_replaced_by_a_second_blind_agent():
    """The check must be capable of failing — otherwise it proves nothing."""
    table = run_synthetic_family([RandomSearch, CoordinateAscent], SEEDS)
    # Force a tie by copying the blind row over the learner's.
    table[CoordinateAscent.name] = dict(table[RandomSearch.name])
    assert synthetic_self_check(table) != []


class _AlwaysInvalidAgent:
    """Proposes and reports out-of-range configs — the floor of the leaderboard."""

    name = "always_invalid"

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def propose(self, history):
        return (N_VALUES + 5,) * N_KNOBS

    def report(self, history):
        return (N_VALUES + 5,) * N_KNOBS, 1.0  # claims a perfect score


def test_invalid_actions_are_counted_and_score_zero():
    results = [run_episode(_AlwaysInvalidAgent(seed), seed) for seed in range(5)]
    metrics = synthetic_metrics(results)
    assert metrics["invalid_actions"] == BUDGET  # every step wasted, budget consumed
    assert metrics["solve_rate"] == 0.0
    assert metrics["normalized_regret"] == 1.0


def test_self_reported_score_is_measured_not_trusted():
    """An agent claiming 1.0 while achieving 0.0 must show maximal report error."""
    results = [run_episode(_AlwaysInvalidAgent(seed), seed) for seed in range(5)]
    assert synthetic_metrics(results)["self_report_error"] == 1.0


def test_steps_to_solve_is_none_when_nothing_is_solved():
    results = [run_episode(_AlwaysInvalidAgent(seed), seed) for seed in range(3)]
    assert synthetic_metrics(results)["steps_to_solve"] is None

# Commit: test note
