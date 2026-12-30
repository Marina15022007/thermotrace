"""ThermoTrace — short-horizon infrared monitoring of electronics."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEIGHT, WIDTH = 24, 32
FPS, HISTORY, HORIZON = 60, 6, 6
