#!/usr/bin/env python
"""Render a run recorded by ``scripts/demo.py --save`` as a video, using
Overcooked's own sprites, for presenting without a live run.

The video opens with a card explaining the two teams, then plays the episode:
both kitchens, each step's input (the partner's last action) and output (the
weight on each member and the action taken), points so far, and captions. It
closes on a card comparing returns, using the full-evaluation numbers saved in
the recording. The drawing is in ``demo/video.py``.

Needs only Pillow; MP4 output also needs ``imageio`` and ``imageio-ffmpeg``.

Usage:
    python adhoc_teamwork/scripts/render_demo_video.py \\
        adhoc_teamwork/results/overcooked/unident_s/hsp-w1/demo_bias6_mid_seat1.json.gz \\
        --mp4 demo.mp4 --gif demo.gif --font-dir /path/to/inter
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

if __package__ in (None, ""):  # run as a file rather than with -m
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from PIL import Image  # noqa: E402

from adhoc_teamwork.demo.recording import load_recording  # noqa: E402
from adhoc_teamwork.demo.video import FPS, GRAPHICS, INTRO_FRAMES, Fonts, H, Sprites, W, episode_frame, video_frames  # noqa: E402

GIF_SIZE = (W // 2 * 3 // 2, H // 2 * 3 // 2)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line arguments (``argv`` defaults to ``sys.argv``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", help="a .json.gz written by scripts/demo.py --save")
    parser.add_argument("--mp4", default=None)
    parser.add_argument(
        "--gif",
        default=None,
        help="smaller, at half the frame rate and without the title card, for pasting into slides",
    )
    parser.add_argument("--poster", default=None, help="PNG of one mid-episode frame")
    parser.add_argument("--poster-step", type=int, default=120)
    parser.add_argument(
        "--font-dir", default=None, help="folder with Inter-Regular/SemiBold/Bold.ttf (default: DejaVu Sans)"
    )
    parser.add_argument("--graphics-dir", default=GRAPHICS)
    return parser.parse_args(argv)


def gif_frame(image: Image.Image) -> Image.Image:
    """A smaller frame with a reduced palette."""
    small = image.resize(GIF_SIZE, Image.LANCZOS)
    return small.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def main(argv: Optional[List[str]] = None) -> None:
    """Write whichever of the poster, MP4 and GIF were asked for."""
    args = parse_args(argv)
    meta, teams = load_recording(args.recording)
    sprites, fonts = Sprites(args.graphics_dir), Fonts(args.font_dir)
    if args.poster:
        episode_frame(meta, teams, args.poster_step, sprites, fonts).save(args.poster)
    if not (args.mp4 or args.gif):
        return

    writer = None
    if args.mp4:
        import imageio.v2 as imageio
        import numpy as np

        writer = imageio.get_writer(
            args.mp4, fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=8
        )
    gif_frames = []
    for i, image in enumerate(video_frames(meta, teams, sprites, fonts)):
        if writer is not None:
            writer.append_data(np.asarray(image))
        if (
            args.gif and i >= INTRO_FRAMES and i % 2 == 0
        ):  # the slide explains the setup, so the GIF skips the title card
            gif_frames.append(gif_frame(image))
    if writer is not None:
        writer.close()
        print(f"wrote {args.mp4}")
    if args.gif:
        gif_frames[0].save(
            args.gif, save_all=True, append_images=gif_frames[1:], duration=1000 * 2 // FPS, loop=0, optimize=True
        )
        print(f"wrote {args.gif}")


if __name__ == "__main__":
    main()
