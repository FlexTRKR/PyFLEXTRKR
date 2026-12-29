#!/usr/bin/env python
"""
Stack the PNG frames of two animations frame by frame (PyFLEXTRKR on top, IDL FLEXTRKR at the bottom) and make one mp4 for each month.

A time that only one of the two has gets a blank (white) half, so that a missing hour is visible and the two never get out of step.

Usage:
    python stack_mcsidc_animations.py -s 2021-07-01T00 -e 2021-07-31T23 --top DIR/pyflextrkr_mcsidc_ --bottom DIR/idl_mcsidc_ \
        --output OUTDIR --workers 32
"""
import argparse
import os
from multiprocessing import Pool

import pandas as pd
from PIL import Image

from pyflextrkr.visualization.animation import frames_in_range, make_animation


def stack_pair(args):
    """
    Put two PNG files on top of each other (the module docstring says what happens if one does not exist).

    Args:
        args: tuple (top file or None, bottom file or None, (width, height) of one frame, output file)

    Returns:
        outfile: string
    """
    top, bottom, (width, height), outfile = args
    image = Image.new("RGB", (width, 2 * height), "white")
    # Loop over the two halves
    for half, path in enumerate((top, bottom)):
        if path is not None:
            with Image.open(path) as frame:
                frame = frame.convert("RGB")
                # (the two have the same figure size; a difference of a pixel from rounding is removed)
                image.paste(frame if frame.size == (width, height) else frame.resize((width, height), Image.LANCZOS), (0, half * height))
    image.save(outfile, compress_level=1)
    return outfile


def main():
    """Read the command line, stack the frames and make the mp4 files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-s", "--start", required=True, help="first time, YYYY-MM-DDThh")
    parser.add_argument("-e", "--end", required=True, help="last time")
    parser.add_argument("--top", required=True, help="folder and base name of the top frames (files <top>YYYYMMDD_HHMMSS.png)")
    parser.add_argument("--bottom", required=True, help="folder and base name of the bottom frames")
    parser.add_argument("--output", required=True, help="folder of the stacked frames (frames/) and the mp4 files")
    parser.add_argument("--fps", type=float, default=2, help="frames per second (default: 2)")
    parser.add_argument("--width", type=int, default=1920, help="width of the video in pixels (default: 1920)")
    parser.add_argument("--quality", type=int, default=24, help="CRF of x264, lower is better (default: 24)")
    parser.add_argument("--workers", type=int, default=16, help="processes (default: 16)")
    args = parser.parse_args()
    framedir = os.path.join(args.output, "frames")
    os.makedirs(framedir, exist_ok=True)

    # The frames of both by their time (the 15 characters after the base name)
    found = []
    for prefix in (args.top, args.bottom):
        folder, base = os.path.split(prefix)
        files = frames_in_range(folder + "/", base, args.start, args.end)
        found.append({os.path.basename(f)[len(base):len(base) + 15]: f for f in files})
    times = sorted(set(found[0]) | set(found[1]))
    if len(times) == 0:
        raise SystemExit("No frames in the period")
    print(f"Frames: top {len(found[0])}, bottom {len(found[1])}, only one of them at {len(set(found[0]) ^ set(found[1]))} times")
    with Image.open(next(iter((found[0] or found[1]).values()))) as first:
        size = first.size
    tasks = [(found[0].get(t), found[1].get(t), size, os.path.join(framedir, f"mcsidc_stacked_{t}.png")) for t in times]
    with Pool(args.workers) as pool:
        stacked = pool.map(stack_pair, tasks, chunksize=4)

    # Loop over the calendar months: one mp4 each
    months = pd.Series(stacked, index=pd.to_datetime(times, format="%Y%m%d_%H%M%S"))
    for month, files in months.groupby(months.index.strftime("%Y-%m")):
        name = f"mcsidc_pyflextrkr_idl_{files.index[0]:%Y-%m-%d}_{files.index[-1]:%Y-%m-%d}.mp4"
        code = make_animation(list(files), os.path.join(args.output, name), playback_fps=args.fps, video_quality=args.quality, output_width=args.width)
        if code != 0:
            raise SystemExit(f"ffmpeg failed for {month}")


if __name__ == "__main__":
    main()
