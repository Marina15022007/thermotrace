"""Rebuild the small, redistributable CPU sequences. Never unpickle downloads."""
import hashlib
import json
import pickletools
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://raw.githubusercontent.com/sheldonucr/commercial_thermal_map_dataset/"
REV = "cdd178f2ee694da790af0e0a2294ce90ac41517b"


def weights(n, m):
    """Fraction of each source pixel within each of m output bins."""
    e = np.linspace(0, n, m + 1)[:, None]
    x = np.arange(n)
    return (np.minimum(e[1:], x + 1) - np.maximum(e[:-1], x)).clip(0) * m / n


def load_raw(path, digest, h, w):
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(f"{BASE}{REV}/data_files/{path.name}", timeout=90) as r:
            raw = r.read(24_000_000)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {path.name}")
    # Only the pinned Intel files have this exact little-endian float64 block.
    blocks = [v for op, v, _ in pickletools.genops(raw)
              if op.name == 'BINBYTES' and len(v) == 100 * h * w * 8]
    if len(blocks) != 1:
        raise ValueError("Unknown layout")
    a = np.frombuffer(blocks[0], dtype='<f8').reshape(100, h, w)
    if not np.isfinite(a).all() or a.min() < -40 or a.max() > 200:
        raise ValueError(f"Invalid temperature array: {path.name}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return a


def prepare(raw_dir, cpu, h, w):
    manifest = json.loads((ROOT / f'data/{cpu}_sources.json').read_text())
    out = {}
    for name, digest in manifest.items():
        a = load_raw(raw_dir / f"CPU_{cpu}_{name}.pkl", digest, h, w)
        rotated = np.rot90(a, -1, axes=(1, 2))
        low = weights(w, 24) @ rotated @ weights(h, 32).T
        # Deci-degrees, first differences for compact, lossless storage.
        temps = np.rint(10 * low).astype('<i2')
        out[name] = np.diff(temps, axis=0, prepend=np.zeros_like(temps[:1]))
        out[name + "_ref"] = a.max((1, 2)).round(4).astype('<f4')
        print(f"{name:16s} {a.min():5.1f} … {a.max():5.1f} °C")
    np.savez_compressed(ROOT / f'data/{cpu}.npz', **out)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=ROOT/'raw')
    raw = parser.parse_args().raw
    prepare(raw, "i7", 185, 154)
    prepare(raw, "i5", 177, 166)
