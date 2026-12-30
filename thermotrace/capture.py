"""Optional MLX90640 logger for a supported SBC. No control of cooling hardware."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from . import WIDTH, HEIGHT
from .__main__ import HEADER
from .model import states


def capture(sensor, stream, count, limit, clock=time.monotonic):
    writer = csv.writer(stream)
    writer.writerow(HEADER)
    start = clock()
    dropped = 0
    for i in range(count):
        pixels = [0.] * (WIDTH * HEIGHT)
        while True:
            try:
                sensor.getFrame(pixels)
                break
            except ValueError:
                dropped += 1
                if dropped >= 10:
                    raise RuntimeError("Ten consecutive invalid frames. Check I²C.")
        dropped = 0
        elapsed = clock() - start
        row = next(states(np.reshape(pixels, (1, HEIGHT, WIDTH)), limit))
        writer.writerow([f"{elapsed:.8f}", *pixels])
        stream.flush()
        print(f"#{i}  t={elapsed:.3f}  peak={row['peak_c']:.2f} °C  {row['status']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--frames", type=int, default=100)
    p.add_argument("--limit", type=float, required=True, help="Local test threshold, °C")
    args = p.parse_args()
    if args.frames <= 0 or not np.isfinite(args.limit):
        p.error("Use a positive frame count and finite temperature limit")
    import board
    import adafruit_mlx90640 as mlx

    sensor = mlx.MLX90640(board.I2C())
    sensor.refresh_rate = mlx.RefreshRate.REFRESH_2_HZ
    with args.file.open('x', newline='', encoding='utf-8') as f:
        capture(sensor, f, args.frames, args.limit)


if __name__ == "__main__":
    main()
