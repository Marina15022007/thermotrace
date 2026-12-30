"""Recordings. High-resolution peaks are targets only, never model inputs."""
import numpy as np

from . import ROOT


def recordings(cpu="i7"):
    if cpu not in ("i5", "i7"):
        raise ValueError("Expected i5 or i7")
    with np.load(ROOT / f"data/{cpu}.npz", allow_pickle=False) as pack:
        return {key: (pack[key].cumsum(0) / 10.0, pack[key + "_ref"].astype(float))
                for key in pack.files if not key.endswith("_ref")}
