# User guide

How to install the code, run every part of it, and test it. For how it is organized and
how to extend it, see [ARCHITECTURE.md](ARCHITECTURE.md); for what was found,
[RESULTS.md](RESULTS.md).

All commands run from the repository root. Every script prints its options with `--help`.

- [What you need](#what-you-need)
- [Quickstart on the gridworld](#quickstart-on-the-gridworld)
- [Real Overcooked on a Slurm cluster](#real-overcooked-on-a-slurm-cluster)
- [Running real Overcooked locally](#running-real-overcooked-locally)
- [Learned fixed weights](#learned-fixed-weights)
- [Training new policies](#training-new-policies)
- [Tables and plots](#tables-and-plots)
- [Live demo](#live-demo)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)

## What you need

There are two environments, and they need different things.

| | Gridworld | Real Overcooked |
|---|---|---|
| For | trying the whole pipeline on a laptop | the experiments in RESULTS.md |
| Python | 3.9 or newer | 3.9, with `gym==0.22` and `numpy==1.22` |
| Install | `pip install -r adhoc_teamwork/requirements.txt` | the `zsceval` conda environment (`ZSC-Eval/environment.yml`), or see [locally](#running-real-overcooked-locally) |
| Policies | trained in minutes | a ZSC-Eval policy pool (below) |
| Hardware | any CPU | evaluation: any CPU. Training: a GPU helps |

**The policy pool** holds ZSC-Eval's trained agents, which serve as sub-policies,
partners and baselines. It is not in this repository:

```bash
git clone https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool policy_pool
export ZSC_POLICY_POOL=$PWD/policy_pool
```

Or fetch one layout's checkpoints into an existing pool, verifying each file's SHA-256:

```bash
python -m adhoc_teamwork.scripts.download_policy_pool --layout random3 --out $ZSC_POLICY_POOL
```

This skips the pool's `policy_config/*.pkl` files on purpose, because unpickling a
downloaded file can run arbitrary code. Generate them with ZSC-Eval's
`shell/store_config.sh`, or copy them from a copy you already trust. Checkpoints
themselves load with `weights_only=True`.

## Quickstart on the gridworld

A small Overcooked-style kitchen that needs no ZSC-Eval. The six steps take a few minutes
on a laptop. `configs/demo.yaml` lists the settings behind the results in
`adhoc_teamwork/results/`.

```bash
pip install -r adhoc_teamwork/requirements.txt

# 1. Train the population of diverse self-play coordination policies.
python -m adhoc_teamwork.scripts.train_population --out out/population

# 2. Cross-play compatibility matrix: which members work well together.
python -m adhoc_teamwork.scripts.build_crossplay_matrix --population out/population --out out/crossplay

# 3. Train the partner trajectory encoder and the weighting network
#    (sub-policies frozen; trained against a restricted set of scripted partners).
python -m adhoc_teamwork.scripts.train_adaptive_ensemble --population out/population --out out/ensemble

# 4. Learn one fixed set of weights instead, with CMA-ES.
python -m adhoc_teamwork.scripts.evolve_static_weights --population out/population --out out/static \
    --n-generations 20 --episodes-per-candidate 8 --partners-per-generation 4

# 5. Compare methods on held-out partners: self-play, static ensemble, policy
#    selection, adaptive ensemble.
python -m adhoc_teamwork.scripts.evaluate --population out/population \
    --ensemble out/ensemble/ensemble.pt --out out/evaluation

# 6. Ablation: learned against uniform weighting of the same sub-policies.
python -m adhoc_teamwork.scripts.run_ablation --population out/population \
    --ensemble out/ensemble/ensemble.pt --out out/ablation
```

The gridworld (`envs/gridworld_overcooked.py`) keeps the property that matters here: the
two roles are symmetric, so independently trained policies settle on different, often
incompatible conventions about who does what. It is for trying the pipeline; no result in
RESULTS.md comes from it.

## Real Overcooked on a Slurm cluster

Written for the UMIACS cluster; other Slurm clusters need different `#SBATCH` lines in
`slurm/run.sbatch` and paths in `slurm/env.sh`. One-time setup:

```bash
export ADHOC_SCRATCH=/cmlscratch/$USER/adhoc_teamwork      # checkpoints, results and logs
mkdir -p $ADHOC_SCRATCH/logs
/path/to/envs/zsceval/bin/python -m venv --system-site-packages $ADHOC_SCRATCH/venv
$ADHOC_SCRATCH/venv/bin/pip install pytest cma

# Build each layout's cached motion planner once, before any parallel jobs.
sbatch -J adhoc-prepare --gres=gpu:0 adhoc_teamwork/slurm/run.sbatch \
    python -m adhoc_teamwork.scripts.validate_overcooked --layouts unident_s random0_medium --prepare-only

# Check the adapter against ZSC-Eval's published benchmark numbers.
sbatch -J adhoc-validate adhoc_teamwork/slurm/run.sbatch \
    python -m adhoc_teamwork.scripts.validate_overcooked --layouts unident_s --out $ADHOC_SCRATCH/runs/validation
```

Then submit experiments. One command submits the evaluation jobs, plus one
train-then-evaluate job per training seed:

```bash
POPULATION=hsp-w1 ARMS="actor_critic:sp+biased" SEEDS="0 1 2 3 4" bash adhoc_teamwork/slurm/submit_overcooked.sh
```

An **arm** is one way of training,
`<estimator>:<training partners>[:<ablation>[:<action rule>[:ft]]]`:

| Part | Choices |
|---|---|
| estimator | `actor_critic`, `reinforce` (the adaptive ensemble), `cmaes` (fixed weights) |
| training partners | `sp`, `sp+biased`, `all-gen`, `no-sp`, `no-biased`, `no-mep`, `no-traj` |
| ablation | `none`, `memoryless`, `no_partner_action`, `static` (one learned constant weight vector) |
| action rule | `sample`, `argmax`, `select`, `select_argmax`, `anneal[@<end>]`, `anneal@<start>-<end>` |
| `ft` | start from the finished run of the same arm trained by sampling |

The header of `slurm/submit_overcooked.sh` lists every setting. Results go to
`$ADHOC_SCRATCH/runs/<layout>/<population>/<arm>/seed<S>/`.

- **Preemption.** Training and evaluation resume from their last checkpoint or finished
  cell, so re-running anything is safe.
- **Queue limits.** Scavenger allows 500 queued jobs per user, which is why each training
  run evaluates itself in the same job (`slurm/chain.sh`).
- **GPUs.** `run.sbatch` asks for any Turing or Pascal GPU: the jobs are bound by Python
  environment stepping, and these are far easier to get than newer ones.
- **Code changes.** Jobs import the code when they start. Submit a long sweep from a copy
  of the repository (and `ADHOC_REPO` pointing to it) if you will edit the code meanwhile.

**Watching runs live.** Logs are in `$ADHOC_SCRATCH/logs/`. To mirror progress to Weights
& Biases, put your own settings in `$ADHOC_SCRATCH/local.env`, which is outside the
repository, so each person's stay separate:

```bash
export WANDB_ENTITY=<your entity>
export WANDB_PROJECT=<your project>
```

`submit_overcooked.sh` then also starts `scripts/sync_wandb.py`. It only reads files the
jobs already write, so training has no dependency on wandb.

## Running real Overcooked locally

The cluster is not needed for evaluation or the tests. On a Linux or WSL machine with
[uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.9 --seed venv
grep -v '^-e' ZSC-Eval/requirements.txt > /tmp/requirements.txt
uv pip install --python venv/bin/python "setuptools<66" "wheel<0.40"
uv pip install --python venv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.8.0+cu128" "torchvision==0.23.0+cu128" -r /tmp/requirements.txt pytest pyyaml matplotlib cma
export PYTHONPATH=$PWD:$PWD/ZSC-Eval OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

This uses CUDA 12.8 rather than the 11.8 in `environment.yml`, for newer GPUs. Replaying
the validation this way matches the cluster's run closely (r = 1.000 over 240 pairings on
each layout, mean absolute difference 0.15).

Use `--device cpu` for evaluation, and run several jobs at once instead. One cell of 20
episodes took 2.8 s on CPU against 4.8 s on an RTX 5080 for a single policy, and 6.6 s
against 12.5 s for a 12-member ensemble: the networks are small and each step moves a small
batch, so transfers outweigh any speedup, and the environment itself is Python on the CPU.
Add `--partner-groups biased` to `benchmark_overcooked` for just the primary comparison.

## Learned fixed weights

`scripts/evolve_static_weights.py` finds the single weight vector with the highest mean
return over a set of training partners, with CMA-ES. It is the baseline that tells apart
*favoring better members* and *adapting to the partner*.

```bash
python -m adhoc_teamwork.scripts.evolve_static_weights --env overcooked --layout unident_s \
    --population hsp-w1 --train-partners sp+biased --action-rule argmax --device cuda --out out/static
python -m adhoc_teamwork.scripts.benchmark_overcooked --what static --layout unident_s \
    --population hsp-w1 --weights out/static/weights.json --out out/static/eval
```

Choose the action rule the weights will be used with (`sample` or `argmax`). The defaults
play 64,000 episodes, as many as the adaptive ensemble's main runs: about 6 hours on one
RTX 2080 Ti. A run resumes from `state.json`. On the cluster, use the arms `cmaes:<partners>`
and `cmaes:<partners>:none:argmax`.

## Training new policies

ZSC-Eval's own trainers, wrapped for Slurm. They write their runs to `$ZSC_RESULTS_DIR`
(set by `slurm/env.sh`, on scratch) and cannot resume, so a preempted run restarts from the
beginning:

```bash
# One HSP pair (biased agent + its teammate) with the reward weights of the pool's
# hsp<exp>, and a new random seed. About an hour with 16 CPUs.
sbatch -J pair --ntasks=16 adhoc_teamwork/slurm/run.sbatch bash adhoc_teamwork/slurm/train_hsp_pair.sh random3 20
# A 10-member TrajeDi stage-1 population. About a day.
sbatch -J traj --ntasks=16 --mem=64gb --time=3-00:00:00 adhoc_teamwork/slurm/run.sbatch \
    bash adhoc_teamwork/slurm/train_traj_population.sh random3 10
# Collect finished runs for the hsp-w1-new and traj-new10 populations.
python -m adhoc_teamwork.scripts.extract_new_policies --layout random3
```

## Tables and plots

```bash
# One layout and population: tables, plots and summary.json. Safe while jobs still run.
python -m adhoc_teamwork.scripts.analyze_overcooked --root $ADHOC_SCRATCH/runs --layout unident_s --population hsp-w1

# All of them, copying the summaries into adhoc_teamwork/results/overcooked/.
sbatch -J adhoc-analyze --gres=gpu:0 adhoc_teamwork/slurm/run.sbatch bash adhoc_teamwork/slurm/analyze_all.sh

# The tables in RESULTS.md, from the committed summaries. Needs no cluster.
python -m adhoc_teamwork.scripts.report_tables
python -m adhoc_teamwork.scripts.gain_breakdown

# How concentrated the trained weights are, and how often blending changes the action.
python -m adhoc_teamwork.scripts.blending_stats --layout unident_s --population hsp-w1 --out blending.jsonl
```

## Live demo

`scripts/demo.py` plays one episode of a trained ensemble next to another team with the same
held-out partner, and draws both kitchens and the weights in the terminal (about 96x30) as
they play, including what the top-weighted member alone would do. The other team is the same
members at fixed equal weights, or with `--versus` an existing agent (`fcp_s36_3`), or `best`:
the existing agent that scored highest with that partner and seat. It then prints this
episode's returns next to the full evaluation's for that partner and seat.

```bash
source adhoc_teamwork/slurm/env.sh      # on the cluster; CPU only, fine on a login node
python -m adhoc_teamwork.scripts.demo                                    # specialists vs. fixed weights, bias6_mid, seat 1
python -m adhoc_teamwork.scripts.demo --partner bias7_final --position 0  # other specialists, no gain
python -m adhoc_teamwork.scripts.demo --population s2-mix --partner bias10_mid --position 0 --versus best
```

The last one puts the generalists against FCP seed 3, the best of the 35 existing agents with
that partner and seat: 189.4 against 157.0 over the full evaluation. The gain there comes from
blending; fixed equal weights score about the same (195.0).

Loading takes 20-60 s and then it waits for Enter, so start it early. Play takes about 17 s;
Ctrl-C skips to the end. The runs above are recorded (`--save`) in
`results/overcooked/unident_s/<population>/demo_*.json.gz`, and `--replay` plays one back with
any Python 3, without torch or ZSC-Eval. A live run reads the trained network from
`$ADHOC_SCRATCH/runs/`, so point `ADHOC_SCRATCH` at the scratch that holds the runs, or pass
`--ensemble`.

```bash
python adhoc_teamwork/scripts/demo.py --replay adhoc_teamwork/results/overcooked/unident_s/hsp-w1/demo_bias6_mid_seat1.json.gz
```

`scripts/render_demo_video.py` turns a recording into a video drawn with Overcooked's own
sprites. It needs Pillow, and MP4 output also needs `imageio` and `imageio-ffmpeg`:

```bash
python adhoc_teamwork/scripts/render_demo_video.py \
    adhoc_teamwork/results/overcooked/unident_s/hsp-w1/demo_bias6_mid_seat1.json.gz --mp4 demo.mp4 --gif demo.gif
```

## Tests

```bash
pip install pytest
pytest                                    # everything
pytest adhoc_teamwork/tests/unit          # only the unit tests
pytest adhoc_teamwork/tests/unit/training/test_evolve_static_weights.py   # one file
```

On the cluster, `source adhoc_teamwork/slurm/env.sh` first, or submit it:
`sbatch --gres=gpu:0 adhoc_teamwork/slurm/run.sbatch python -m pytest`.

Tests that need ZSC-Eval, a policy pool, `cma` or Pillow skip themselves where those are
missing. How the tests are organized is in
[ARCHITECTURE.md](ARCHITECTURE.md#tests).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `No module named 'zsceval'` | Put the vendored copy on the path: `export PYTHONPATH=$PWD:$PWD/ZSC-Eval`, or source `slurm/env.sh`. |
| Imports come from another ZSC-Eval checkout | One is pip-installed in the conda environment. `PYTHONPATH` as above takes precedence over it. |
| `FileNotFoundError` for a `.pt` file | `ZSC_POLICY_POOL` does not point to a pool, or the layout is missing from it. |
| `FileNotFoundError` for `policy_config/*.pkl` | These are not downloaded; see [the policy pool](#what-you-need). |
| The first run on a layout hangs for minutes | It is computing the layout's motion planner, which is then cached. |
| `checkpoint was trained on [...]` | The `--population` is not the one the network was trained with. |
| `No module named 'cma'` | `pip install cma`. Only the learned fixed weights need it. |
| Job pending for long | Scavenger waits for free GPUs; evaluation and tests can run with `--gres=gpu:0`. |
