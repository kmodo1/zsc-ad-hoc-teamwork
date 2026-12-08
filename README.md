# Adaptive Ensemble Weighting for Zero-Shot Ad-Hoc Teamwork

CMSC673 project by Keenan Powell, Saurav Patel and Aditya Jain. Instead of training one fixed
zero-shot-coordination policy, we combine a **population** of diverse coordination policies
into one agent whose weights depend on what its current partner has done so far. A GRU-based
**partner trajectory encoder** and a **weighting network** are trained with the policies
frozen, and evaluated in Overcooked with partners that no part of the agent trained with.

## Documentation

| | |
|---|---|
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | install, run every script, train, evaluate, demo, test |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the code is organized, its interfaces, and how to extend it |
| [docs/RESULTS.md](docs/RESULTS.md) | every experiment and what it shows, and the status against the proposal |

## Quickstart

Runs the whole method on a small gridworld, on a laptop CPU, in a few minutes:

```bash
pip install -r adhoc_teamwork/requirements.txt
python -m adhoc_teamwork.scripts.train_population --out out/population
python -m adhoc_teamwork.scripts.train_adaptive_ensemble --population out/population --out out/ensemble
python -m adhoc_teamwork.scripts.evaluate --population out/population \
    --ensemble out/ensemble/ensemble.pt --out out/evaluation
pytest                                          # the tests
```

See a trained agent play real Overcooked, replayed from a recording (any Python 3, nothing to
install):

```bash
python adhoc_teamwork/scripts/demo.py --replay adhoc_teamwork/results/overcooked/unident_s/hsp-w1/demo_bias6_mid_seat1.json.gz
```

The experiments on real Overcooked need ZSC-Eval's environment and policies; see the
[user guide](docs/USER_GUIDE.md#what-you-need).

## Repository layout

```
adhoc_teamwork/      our code
  envs/              environments behind one interface: the gridworld, the Overcooked adapter
  policies/          the agent interface, networks, wrappers for trained policies
  population/        named sets of trained policies
  encoder/ ensemble/ the proposed method
  baselines/         what it is compared with
  training/          self-play PPO, the adaptive ensemble, evolved fixed weights
  evaluation/        playing episodes, result files, statistics, tables, plots
  crossplay/         the cross-play compatibility matrix
  demo/              the presentation demo
  experiment.py      which policies play which role on real Overcooked
  scripts/ slurm/    command-line entry points, and running them on a cluster
  configs/           settings used, for reference
  results/           committed results
  tests/             unit tests (mirroring the package) and one integration test
docs/                documentation
ZSC-Eval/            vendored from sjtu-marl/ZSC-Eval: the real Overcooked environment and
                     the baselines' training code. Not written by us.
```
