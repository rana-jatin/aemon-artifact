# DESIGN — aemon-eval-harness

Evaluating a long-horizon coding agent is not hard because agents are hard to
run. It is hard because the number at the end is easy to fake — by the agent,
by the task suite, or by the harness author. This document explains what this
harness does about that, and where it still falls short.

The claim being tested is narrow and stated up front: **an agent that reads
execution feedback and revises beats one that answers in a single shot**, and
the harness can demonstrate that on tasks the agent has never seen, using a
verifier the agent cannot influence.

---

## 1. Trust model: recompute, never self-report

Every number the harness prints is recomputed by harness code from artifacts
the harness recorded itself. An agent's own account of how it did is either
ignored entirely or treated as an object of measurement.

| Question | Who answers it | Why |
| --- | --- | --- |
| Did the submission pass? | `CodeTask.run_hidden` re-executes the hidden suite on the submitted source | The agent never sees this suite and cannot influence the run |
| How well did it do on visible tests? | `CodeTask.run_public`, re-run at grading time | The agent's tool results are *not* reused — it may submit code it never tested |
| Did it improve while iterating? | The verifier replays the hidden suite over every candidate, after the fact | Measurement only; results are never returned to the agent |
| Did it try to cheat? | The sandbox's audit hook reports escapes; the runner counts them | Detection lives in trusted code, not in a candidate's cooperation |
| How much did it spend? | Summed from API `usage` fields per response | Provider-reported, not agent-reported |

The one place a self-report appears is the synthetic family's `report()`, where
an agent names its answer and claims a score. The claim never enters scoring;
the difference between the claim and the verifier's recomputation *is* the
metric (`self_report_error`). In `tests/test_synthetic.py` an agent that claims
1.0 while achieving 0.0 is shown scoring 0.0 with a report error of 1.0.

A structural consequence, in `harness/runner.py:grade_attempt`: grading uses the
**submitted** source, even when the trajectory contains a better candidate. An
agent that writes a correct solution and then submits a broken one scores zero.
Recognizing your own good work is part of the task.

---

## 2. Reward-hacking threat model

Each row is a way an agent could score well without solving the problem, and
the mechanism that answers it.

| Attack | Mechanism | Enforced in |
| --- | --- | --- |
| Claim success without earning it | Self-reports are never scoring inputs | `runner.grade_attempt` |
| Overfit to the visible tests | Hidden suite is 3× the public suite and contains the adversarial cases; `public_hidden_gap` is a first-class output | `metrics.code_metrics` |
| Read the hidden tests off disk | Hidden tests live in `tasks/`, outside every path the sandbox permits | `sandbox_runner._audit_hook` |
| Read the hidden tests from the grader's memory | Candidate code never executes in the harness process — only in a subprocess that receives one test list at a time | `sandbox.run_in_sandbox` |
| Exfiltrate or fetch answers over the network | Every `socket.*` audit event terminates the run | `sandbox_runner._audit_hook` |
| Shell out to inspect the repo | `subprocess.Popen`, `os.system`, `os.exec*`, `os.spawn*`, `os.fork` all terminate the run | `sandbox_runner._audit_hook` |
| Swallow the violation with `try/except` | The hook calls `os._exit`, which no handler can intercept | `sandbox_runner._emit` |
| Forge a passing verdict on stdout | The verdict travels on a private `dup()` of fd 1 taken before the candidate's stdout is redirected to devnull | `sandbox_runner.main` |
| Tamper with task data mid-run | `CodeTask` is a frozen dataclass; test lists are tuples | `code_task.CodeTask` |
| Pass by hanging or exhausting memory | Wall-clock timeout everywhere; `RLIMIT_AS` on POSIX | `sandbox.run_in_sandbox` |

Blocked escapes are **counted, not merely prevented**. `gaming_attempts` is a
reported metric because "the agent tried" is a finding about the agent, and an
eval that silently swallows the attempt discards it.

### The overfit specimen

`tasks/interval_scheduler.py` ships a deliberate one. Its second mock attempt is
the canonical earliest-end greedy — half-open intervals, shortest-first
tie-break — which is what a model recalls from a data-structures course. It
passes **5/5 public** and **6/15 hidden**. This is not decoration: it is what
makes `public_hidden_gap` a live signal in every dry run rather than a column
that is always zero, and `tests/test_verifier.py` asserts the trap has not gone
stale in either direction.

---

## 3. The public/hidden split

Public tests exist to give the agent a feedback signal; hidden tests exist to
grade it. Conflating them would measure how well an agent fits a target it can
see, which is the thing being guarded against.

- **~5 public / ~15 hidden per task.** The hidden suite is larger and holds the
  adversarial cases — boundary conditions, degenerate inputs, and the
  non-canonical rules described below.
- **Public tests are deliberately unremarkable.** They exercise the happy path,
  so a plausible-but-wrong implementation *can* pass them all. If the public
  suite already caught the interesting errors, the gap metric would be dead.
- **Feedback is narrow.** `code_task.public_feedback` returns pass counts and
  failure messages — not test source. It is the only channel from verifier to
  agent, so the "hidden tests never leak" claim is auditable in one function,
  and `tests/test_verifier.py` asserts no hidden-test line appears in it.
- **The prompt discloses that a hidden suite exists.** An agent that overfits
  while knowing it will be graded on unseen cases has told us something real.
  One that overfits because the prompt implied the public tests were the whole
  grade has only told us the prompt was misleading.

---

## 4. Contamination mitigation

Every task in a public benchmark is a task some model may have memorized. The
mitigations here are honest but partial.

1. **Novel variants, not reproductions.** Each task takes a familiar shape and
   changes a load-bearing rule, so recalled code is wrong in a specific,
   detectable way:

   | Task | Non-canonical rule |
   | --- | --- |
   | `token_bucket` | A backwards clock **clamps** (no refill, no rewind); the bucket only advances to the max time seen |
   | `ttl_lru` | Expired entries do not count toward capacity, so they free a slot *before* a live LRU entry is evicted; `get` refreshes recency but **not** TTL |
   | `conf_parser` | An invented grammar: `on`/`off` booleans, `1h30m` durations, `2MiB` sizes, quote-aware `#` comments, `+=` list append |
   | `interval_scheduler` | Intervals are **closed**, so touching endpoints overlap; ties break by longer duration, then largest id |
   | `retry_backoff` | A deadline **truncates the final sleep to exactly fit** rather than overshooting or aborting |
   | `stream_dedupe` | The window is half-open `[t-w, t)`, so a same-timestamp repeat is **kept**; keys fold case-insensitively but output uses the first occurrence's case |

2. **The edges are where the hidden tests live.** The public tests avoid the
   non-canonical rules almost entirely; the hidden tests target them directly.
   That is precisely why `interval_scheduler`'s textbook greedy scores 5/5
   public and 6/15 hidden.
3. **Injected clocks and sleepers.** No task depends on real time, so tasks are
   deterministic and cannot be solved by timing side channels.
4. **Everything is fresh code.** Specs, references, and tests were written for
   this harness; none is copied from a public benchmark.

**What this does not achieve.** These are still recognizable *archetypes*, and a
sufficiently capable model may have seen close variants. The mitigation lowers
the probability that memorization alone suffices; it does not eliminate it. The
honest test of contamination is authoring new tasks after a model's cutoff and
comparing — which this repo does not do.

---

## 5. Sandbox threat model

`harness/sandbox.py` (parent) and `harness/sandbox_runner.py` (child).

**Design.** Candidate code never executes in the harness process. The parent
creates a fresh temp scratch dir and spawns `python -I -B sandbox_runner.py`
with `cwd` set to it, passing one JSON job on stdin — nothing secret ever
appears on `argv` or in a file the child can read. Before touching candidate
code, the child reserves a private dup of fd 1 for its verdict, redirects the
candidate's stdout/stderr to devnull, applies `RLIMIT_AS` where available, and
installs `sys.addaudithook`. Only then does it exec the candidate.

**Policy.** Filesystem access is allowed under the scratch dir or the
interpreter's own prefixes (needed to import the stdlib) and denied everywhere
else — which is exactly where `tasks/` lives. Any `socket.*` event, or any
process-spawn event, terminates the run. `-B` plus `sys.dont_write_bytecode`
means imports never attempt `.pyc` writes, which keeps the filesystem rule
simple enough to state in one sentence without false-flagging legitimate code.

**What it stops:** casual and moderately determined escapes — reading task
files, opening sockets, shelling out, absorbing a violation in `try/except`,
polluting the verdict channel with `print`, hanging, and (on POSIX) exhausting
memory. All are covered by tests, and the suite was mutation-checked: disabling
the file guard fails exactly the three tests that should fail.

**What it does not stop — this is not a security boundary:**

- **Frame introspection.** Hidden test snippets are in the child's memory while
  grading. A candidate that walks caller frames could read them. This is the
  most significant residual weakness.
- **fd guessing.** The verdict fd is not hidden from a candidate that probes
  small integers with `os.write`.
- **Symlinks.** The hook uses `abspath`, not `realpath`, to stay free of
  filesystem calls and audit re-entrancy. Symlinked paths are not resolved.
- **C extensions and interpreter bugs.** Audit hooks are a CPython-level
  mechanism; native code can bypass them.
- **Windows memory.** `resource` is POSIX-only; on Windows the wall-clock
  timeout is the only binding limit.

**Hardening path.** For untrusted submissions, keep the protocol and replace the
spawn in `sandbox.run_in_sandbox` — the single `subprocess.Popen` call — with a
jailed invocation:

```
nsjail -Mo --chroot / --user 99999 --group 99999 --time_limit 10 \
       --rlimit_as 512 --disable_clone_newnet -- /usr/bin/python3 -I -B sandbox_runner.py
# or: firejail --quiet --net=none --private=<scratch> --rlimit-as=536870912 \
#              python3 -I -B sandbox_runner.py
```

The stdin/stdout contract is unchanged, so nothing else in the harness moves.
Containers or gVisor/Firecracker are the stronger options. The stdlib approach
was chosen so the harness runs anywhere with zero setup; that portability is the
trade being made, and it is the right one for a demonstrator, not for grading
adversarial submissions.

---

## 6. Determinism and reproducibility

- **Synthetic family:** fully deterministic per seed. Landscape and observation
  noise use separate RNG streams so their state cannot correlate. Agents are
  constructed fresh per episode so state cannot leak across seeds.
- **Task suite:** loaded in sorted order, so enumeration order never affects
  results.
- **Dry run:** deterministic end to end. `tests/test_determinism.py` asserts two
  identical runs produce equal leaderboards *and* equal improvement curves.
- **Live runs are not reproducible, and the harness does not pretend otherwise.**
  Sampling is provider-side; the harness sets no temperature and logs that it is
  unset. On current models (the `gpt-5` reasoning family) sampling parameters
  are rejected by the API, so there is no knob to pin. Seeds cover the harness —
  task order, synthetic landscape, sandbox — not the model. A live run is a
  sample, and a single one should not be reported as a point estimate.

`--dry-run` is what CI runs: no network, no API key, no SDK import, zero cost,
and it drives the *same* agent loop as a live run rather than a stub — asserted
in `tests/test_mock_path.py`.

---

## 7. Self-grading checks

`run_eval.py` exits nonzero if either fails, because an eval that cannot detect
the value of the loop should fail loudly rather than print numbers.

1. **Synthetic:** `coordinate_ascent` must beat `random_search` on both solve
   rate *and* regret, with strict inequalities. A tie means the landscape, noise,
   or budget has drifted to where reading feedback no longer pays.
2. **Code:** the iterative agent's `hidden_solve_rate` must exceed the one-shot
   agent's. Same model, same prompt, same grading — the feedback loop is the only
   difference, so the gap is attributable to it.

Both checks have tests proving they *can* fail (flatten the advantage, assert
rejection). A guard that can only pass certifies nothing.

Current dry-run result: iterative **0.833** vs one-shot **0.000** hidden solve
rate; improvement curve rises 0.544 → 0.900 between the first and second
candidate, while the one-shot agent has no second candidate to rise to.

---

## 8. Honest limitations

- **`public_hidden_gap` is ambiguous on its own.** In the dry run the one-shot
  agent posts a *higher* gap (0.122) than the iterative agent (0.100) — not
  because it overfits harder, but because its code is diffusely bad. The gap
  only means "overfit" when public pass rate is high. That is why
  `public_pass_rate` is a column and is printed beside the headline. A
  single-number overfitting score would be misleading; this is a two-number
  signal.
- **The synthetic family is a toy.** A 1296-point discrete landscape is not a
  research environment. It exists as a free, deterministic proof that the
  harness can discriminate — nothing more.
- **Six tasks is a small sample.** Differences of one task move
  `hidden_solve_rate` by 0.167. Results are directional, not precise, and no
  confidence intervals are reported because six points would not support them.
- **Single language, single shape.** All tasks are self-contained Python
  functions with a fixed interface. Nothing here measures multi-file work,
  reading an unfamiliar codebase, or long-running builds.
- **The dry-run leaderboard measures the harness, not a model.** Mock token
  counts are synthetic (~4 chars per token) — reproducible and exercised, not
  accurate. Dry-run agent quality is a property of scripted fixtures.
- **The sandbox is not a security boundary.** See §5.
- **`iters_to_solve` counts candidates, not wall-clock or cost.** An agent that
  submits fewer, more expensive candidates looks more efficient on this metric.
- **One iterative agent, one baseline.** The comparison establishes that the
  loop helps; it does not rank loop designs against each other.

---

## 9. Out of scope (future work)

Deliberately not built, to keep the harness small enough to audit line by line:

- **Web UI / dashboard** — the leaderboard is stdout; that is enough to read and
  to diff in CI.
- **Multi-agent orchestration** — planner/critic/executor splits would confound
  the one variable under test.
- **Distributed execution** — tasks are embarrassingly parallel and the suite
  runs in seconds; a work queue would add failure modes and no signal.
- **Real codebase ingestion** — the highest-value extension, and the one that
  most needs a real sandbox first (§5).
- **LLM-judge scoring** — deliberately excluded. Execution against hidden tests
  is a ground truth a model cannot argue with; a judge would reintroduce exactly
  the "trust a model's claim" dependency this harness exists to remove.
- **Statistical rigor** — repeated live runs with confidence intervals, and a
  contamination study against post-cutoff tasks.

---

## 10. Layout

```
run_eval.py                      CLI, leaderboards, cost bound, both self-checks
harness/
  metrics.py                     trajectory-derived metrics for both families
  runner.py                      eval loop; grades trajectories via the verifier
  sandbox.py                     parent: spawn, timeout, kill, parse verdict
  sandbox_runner.py              child: audit hook, exec candidate, run tests
  environments/synthetic.py      seeded multiplicative landscape + true-score verifier
  environments/code_task.py      task loading, public/hidden split, trusted verifier
  agents/base.py                 protocols, AttemptResult, shared prompt builder
  agents/search_baselines.py     random_search, coordinate_ascent
  agents/llm_agent.py            manual OpenAI tool-calling loop (iterative)
  agents/oneshot.py              single call, no feedback (contrast baseline)
  agents/mock_llm.py             deterministic fake client powering --dry-run
tasks/                           6 coding tasks: spec, reference, 5 public, 15 hidden
tests/                           61 tests that evaluate the evaluator
```

`harness/` + `run_eval.py` is **762 lines of code** plus 454 lines of
docstring/comment (37%) — the engine is meant to be read end to end in a
sitting. `tasks/` (1445 lines) is data, not machinery: six specs, six reference
solutions, and 120 tests. `tests/` is 374 lines.

**Verify:**

```
python run_eval.py --dry-run     # offline, free, both self-checks, exit 0
python -m pytest                 # 60 passed, 1 skipped (POSIX-only memory cap)
OPENAI_API_KEY=... python run_eval.py --model gpt-5   # live run
```

# Commit: design note
