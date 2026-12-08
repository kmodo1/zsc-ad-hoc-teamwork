#!/usr/bin/env python
"""Live demo of the adaptive ensemble on real Overcooked, in the terminal.

Our agent (a population's members, weighted by its trained network) and another
team each play an episode with the same held-out partner, in the same seat: the
same members at fixed equal weights, or with ``--versus`` an existing ZSC agent
(``best`` picks the one that scored highest with this partner and seat). The two
episodes run side by side, step by step, and each frame shows the method's input
(our observation, drawn as the kitchen, and the partner's last action) and its
output (one weight per member, what the top-weighted member alone would do, and
the action taken). At the end, one episode's scores are put next to the full
evaluation's means for the same partner and seat, if those files are on this machine.

Usage, from the repository root in the ``zsceval`` environment:
    source adhoc_teamwork/slurm/env.sh     # on the cluster
    python -m adhoc_teamwork.scripts.demo                       # bias6_mid, our agent in seat 1
    python -m adhoc_teamwork.scripts.demo --partner bias7_mid --position 0 --save demo_bias7.json.gz

Loading takes 20-60 s on the cluster, so start it early: it waits for Enter on
the first frame. Ctrl-C during play skips to the end of the episode.

``--replay`` plays a saved run back and needs only Python 3, not torch or
ZSC-Eval, so a saved file is a fallback if the live setup is not available:
    python adhoc_teamwork/scripts/demo.py --replay demo_bias7.json.gz

The drawing is in ``demo/terminal.py`` and the simulation in ``demo/simulate.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

if __package__ in (None, ""):  # run as a file rather than with -m
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from adhoc_teamwork.demo.recording import load_recording, save_recording  # noqa: E402
from adhoc_teamwork.demo.terminal import PlayOptions, Style, play, summary  # noqa: E402


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line arguments (``argv`` defaults to ``sys.argv``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", default="unident_s")
    parser.add_argument("--population", default="hsp-w1")
    parser.add_argument(
        "--partner", default="bias6_mid", help="a held-out partner, e.g. bias6_mid, bias7_final, cole_s25_1"
    )
    parser.add_argument("--position", type=int, choices=[0, 1], default=1, help="which player slot our agent takes")
    parser.add_argument(
        "--arm",
        default="actor_critic-sp+biased",
        help="training run folder under $ADHOC_SCRATCH/runs/<layout>/<population>/",
    )
    parser.add_argument("--run-seed", type=int, default=0, help="which of that arm's training runs")
    parser.add_argument("--ensemble", default=None, help="checkpoint path, instead of --arm and --run-seed")
    parser.add_argument("--pool-root", default=None, help="ZSC-Eval policy pool (default: $ZSC_POLICY_POOL)")
    parser.add_argument("--seed", type=int, default=0, help="episode seed")
    parser.add_argument(
        "--versus",
        default="fixed",
        help="who plays on the right: 'fixed' (our members at fixed equal weights), an existing agent such as fcp_s36_3, "
        "or 'best' (the existing agent that scored highest with this partner and seat)",
    )
    parser.add_argument("--sampled", action="store_true", help="sample actions instead of taking the most probable one")
    parser.add_argument("--save", default=None, help="write the run to this .json.gz, for --replay")
    parser.add_argument("--replay", default=None, help="play back a file written by --save; needs no torch or ZSC-Eval")
    parser.add_argument("--fps", type=float, default=10, help="steps per second for the first --slow-steps steps")
    parser.add_argument("--slow-steps", type=int, default=60)
    parser.add_argument(
        "--fast-fps", type=float, default=40, help="steps per second after that (live play tops out near 30)"
    )
    parser.add_argument("--no-play", action="store_true", help="run (and --save) without drawing")
    parser.add_argument("--no-wait", action="store_true", help="start without waiting for Enter")
    parser.add_argument("--no-color", action="store_true")
    return parser.parse_args(argv)


def prepare_console() -> None:
    """Make ANSI escapes and arrows work in whichever console this is."""
    if os.name == "nt":
        os.system("")  # turns on ANSI escape handling in the Windows console
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


def load_sources(args: argparse.Namespace):
    """(meta, {team: frames}) from a recording, or from a new simulation."""
    if args.replay:
        meta, teams = load_recording(args.replay)
        return meta, {team: iter(frames) for team, frames in teams.items()}
    print(" Loading torch and ZSC-Eval...", flush=True)
    from adhoc_teamwork.demo.simulate import DemoConfig, DemoError, prepare

    names = (
        "layout",
        "population",
        "partner",
        "position",
        "arm",
        "run_seed",
        "ensemble",
        "pool_root",
        "seed",
        "versus",
        "sampled",
    )
    try:
        return prepare(DemoConfig(**{name: getattr(args, name) for name in names}))
    except DemoError as e:
        sys.exit(str(e))


def main(argv: Optional[List[str]] = None) -> None:
    """Play (or replay) one demo, and print the comparison."""
    args = parse_args(argv)
    Style.color = not args.no_color
    prepare_console()
    meta, sources = load_sources(args)
    options = PlayOptions(args.fps, args.slow_steps, args.fast_fps, draw=not args.no_play, wait=not args.no_wait)
    try:
        teams = play(meta, sources, options)
    except KeyboardInterrupt:
        sys.exit("\n Stopped.")
    print(summary(meta, teams))
    if args.save:
        save_recording(args.save, meta, teams)
        print(f" Saved to {args.save}")


if __name__ == "__main__":
    main()
