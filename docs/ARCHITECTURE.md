# Architecture

How the code is organized, the interfaces that hold it together, and how to extend it. For
running it, see [USER_GUIDE.md](USER_GUIDE.md).

## The idea in one paragraph

A **population** of frozen coordination policies is combined into one agent. At every step,
a recurrent **encoder** summarizes what the partner has done so far, a **weighting network**
turns that summary into one weight per policy, and the agent acts with the weighted mixture of
the policies' action distributions. Only the encoder and weighting network are trained, by
playing with a set of **training partners**. Everything is evaluated with **held-out
partners** that no part of the agent trained with.

```
own observation ──────────────┬──> frozen policy 1 ──> action distribution ─┐
                              ├──> frozen policy 2 ──> action distribution ─┤
                              │          ...                                ├─> weighted ─> action
                              └──> frozen policy K ──> action distribution ─┘   mixture
own observation + partner's                                                      ▲
last action ──> encoder (GRU) ──> embedding ──> weighting network ──> K weights ─┘
```

## Packages

| Package | Contents | Depends on |
|---|---|---|
| `envs/` | `TwoAgentEnv` interface, gridworld, real-Overcooked adapter, lock-step parallel envs | nothing here |
| `policies/` | `Agent` interface, networks, wrappers for trained policies, scripted partners | `envs` (scripted partners only) |
| `encoder/`, `ensemble/` | the proposed method | `policies` |
| `baselines/` | one policy alone, fixed weights, voting, hard selection | `ensemble` |
| `population/` | named sets of policies, from disk or a ZSC-Eval pool | `policies`, `training` (gridworld) |
| `training/` | self-play PPO, the adaptive ensemble, evolved fixed weights | all of the above, `evaluation.rollout` |
| `evaluation/` | playing episodes, result files, statistics, tables, plots | `envs`, `policies` |
| `crossplay/` | the cross-play matrix | `evaluation`, `population` |
| `experiment.py` | which policies play which role on real Overcooked | `population` |
| `demo/` | the presentation demo | recording and drawing: standard library (video: Pillow) |
| `scripts/` | command-line entry points, thin wrappers around the above | everything |
| `slurm/` | cluster environment and job submission | `scripts` |

Everything that is particular to ZSC-Eval is behind three files: `envs/zsceval_adapter.py`,
`policies/zsceval_policy.py` and `population/zsceval_pool.py`. The rest runs without it.

`ZSC-Eval/` is vendored from [sjtu-marl/ZSC-Eval](https://github.com/sjtu-marl/ZSC-Eval) and
keeps its own structure and license. Two small local changes are in it: environment workers pin
themselves only to CPUs the job may use (`zsceval/envs/env_wrappers.py`, commit `b80f74e`), and
`$ZSC_RESULTS_DIR` sets where its trainers write (`zsceval/utils/train_util.py`, commit `afd1bc6`).

## Interfaces

Four small interfaces keep the parts independent.

- **`TwoAgentEnv`** (`envs/base.py`): `reset`, `step`, `legal_actions`. Every environment.
- **`Agent`** (`policies/agent_api.py`): `reset`, `act`/`act_batch`, `observe_partner_action`.
  Every player, whether scripted, trained, a baseline or the adaptive ensemble, so evaluation
  code never asks which it has.
- **Policy** (duck-typed; see `policies/networks.py`): `initial_state`, `action_probs`,
  `obs_dim`, `num_actions`. Every sub-policy, ours or ZSC-Eval's.
- **`{name: checkpoint path}`** (`experiment.py`): how populations, partners and baselines are
  named. Names are the keys in every result file.

## Data flow of an experiment

1. `experiment.py` names the population, the training partners and the held-out partners.
   `tests/unit/test_experiment.py` checks that no training partner or sub-policy is in any
   evaluation group.
2. `training/setup.py` builds the environment, population and partner sampler, the same for
   everything that learns.
3. A trainer writes a run folder: `train_adaptive_ensemble` → `ensemble.pt`;
   `evolve_static_weights` → `weights.json`.
4. `scripts/benchmark_overcooked.py` evaluates it and appends one line per (method, partner,
   player position) to `eval/results.jsonl`. Finished lines are skipped on restart.
5. `evaluation/analysis.py` reads all result files of a layout and population into
   `summary.json`, which is committed under `results/overcooked/`.
6. `scripts/report_tables.py` and `scripts/gain_breakdown.py` turn the summaries into the
   tables of RESULTS.md.

## Extending it

| To add | Do this |
|---|---|
| an environment | Subclass `TwoAgentEnv`. |
| an agent or baseline | Subclass `Agent`, or `TorchPolicyAgent` and implement `_forward_probs`; then add it to a `*_methods` function in `scripts/benchmark_overcooked.py`. |
| a population | Write a builder in `experiment.py` and register it in `_POPULATION_BUILDERS`. |
| a set of training partners | Extend `TRAIN_PARTNER_SETS` and `train_partner_groups` in `experiment.py`. |
| a group of evaluation partners | Append it to `all_partner_groups` in `experiment.py` (at the end: episode seeds follow the order). |
| a way to act while training | Add it to `choose_actions` and `ACTION_RULES` in `training/action_rules.py`. |
| an encoder ablation | Add a flag to `TrajectoryEncoder` and a choice to `encoder_options` in `scripts/train_adaptive_ensemble.py`. |
| a result table | Write a function returning a `Table` and register it in `TABLES` in `scripts/report_tables.py`. |

## Conventions

- **Every file** starts with what it is and how to use it, and every public name has a
  docstring. `tests/unit/test_documentation.py` enforces both, and that every source file has
  a unit test file.
- **Scripts** have `parse_args(argv)` and `main(argv)`, so tests can call them.
- **Resumability.** Anything long must survive preemption: write atomically, skip finished work,
  and derive randomness from the seed and the step rather than from where a run was interrupted.
- **Fair comparisons.** Methods meet the same partners, in both player positions, from the same
  episode seeds. Differences are paired over partners, resampling distinct agents rather than
  checkpoints.
- **Formatting and linting**: `ruff format adhoc_teamwork && ruff check adhoc_teamwork`
  (settings in `pyproject.toml`).

## Tests

```
tests/
  helpers.py        small stand-ins (an environment that pays for one action, constant policies)
  unit/             mirrors the package: unit/<area>/test_<file>.py tests <area>/<file>.py
  integration/      one end-to-end run of the whole pipeline on the gridworld
```

Unit tests check one function at a time, with inputs whose result can be worked out by hand;
they do not train or load real policies. The exceptions are contract tests of the two wrappers
around ZSC-Eval, which need the real thing and skip themselves without it.

Correctness against something we did not write is checked separately, by
`scripts/validate_overcooked.py`: it replays ZSC-Eval's published pairings through our adapter,
policy wrapper and rollout code, and compares returns (see
[Validation in RESULTS.md](RESULTS.md#results)).
