"""Replay an included workload or inspect a matrix capture on disk."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from . import FPS, HEIGHT, WIDTH
from .data import recordings
from .model import states, weights, check_frames

HEADER = ['time_s'] + [f'p{i}' for i in range(WIDTH * HEIGHT)]


def read_capture(path):
    with path.open(encoding='utf-8-sig', newline='') as src:
        reader = csv.reader(src)
        if next(reader, None) != HEADER:
            raise ValueError("Expected columns time_s,p0,...,p767")
        rows = np.array([[float(cell) for cell in row] for row in reader])
    if rows.ndim != 2 or rows.shape[1] != len(HEADER):
        raise ValueError("Empty or incomplete frames")
    times = rows[:, 0]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("time_s must be finite and strictly increasing")
    return times, check_frames(rows[:, 1:].reshape(-1, HEIGHT, WIDTH))


def write_capture(dest, times, frames):
    with dest.open('x', encoding='utf-8', newline='') as f:
        out = csv.writer(f)
        out.writerow(HEADER)
        for t, frame in zip(times, frames, strict=True):
            out.writerow([f'{t:.8f}', *frame.ravel()])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpu', choices=['i7', 'i5'], default='i7')
    p.add_argument('--list', action='store_true', help='List available recordings')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--run', help='Recording name (defaults to FLAC on the selected CPU)')
    g.add_argument('--input', type=Path, help='Custom CSV. Threshold-only by default')
    p.add_argument('--experimental-mlp', action='store_true', help='Enable on 60 Hz custom CSV')
    p.add_argument('--limit', type=float, default=90., help='Illustrative threshold in °C')
    p.add_argument('--output', type=Path, help='Save predictions to a fresh CSV')
    p.add_argument('--export', type=Path, help='Save a fresh CSV of sensor pixels')
    args = p.parse_args()
    if args.list:
        for cpu in ('i7', 'i5'):
            print(cpu, ', '.join(recordings(cpu)))
        return
    try:
        if args.input is not None:
            times, frames = read_capture(args.input)
            net = None
            if args.experimental_mlp:
                if len(times) < 7 or not np.allclose(np.diff(times), 1/FPS, rtol=.05):
                    p.error("MLP needs at least seven regular 60 Hz samples")
                net = weights()['all']
                print("Experimental transfer to unvalidated input", file=sys.stderr)
        else:
            runs = recordings(args.cpu)
            if args.run is None:
                args.run = 'encode-flac' if args.cpu == 'i7' else 'flac'
            if args.run not in runs:
                p.error("Unknown workload for this CPU. See --list")
            frames, _ = runs[args.run]
            times = np.arange(len(frames)) / FPS
            net = weights()[args.run if args.cpu == 'i7' else 'all']
        rows = [dict(time_s=round(float(t), 8), **state)
                for t, state in zip(times, states(frames, args.limit, net), strict=True)]
        if args.export:
            write_capture(args.export, times, frames)
        if args.output:
            with args.output.open('x', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print(f"{len(rows)} frames | limit {args.limit:g} °C | "
              f"{'MLP' if net else 'threshold only'}")
        for label in ('forecast', 'limit'):
            selected = [r for r in rows if r['status'] == label]
            if not selected:
                print(f"{label}: none")
                continue
            row = selected[0]
            print(f"{label}: {len(selected)} frames, first at #{row['frame']} "
                  f"({row['time_s']:.3f} s), x={row['x']} y={row['y']} "
                  f"peak={row['peak_c']:.2f} °C, prediction={row['forecast_c']}")
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
