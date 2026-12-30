"""Bundle the local viewer into a single HTML file with no remote requests."""
import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def build(path):
    pack = {"nets": json.loads((ROOT/'models/networks.json').read_text())['models'],
            "records": {}}
    for cpu in ('i7', 'i5'):
        with np.load(ROOT / f"data/{cpu}.npz", allow_pickle=False) as raw:
            for name in sorted(raw.files):
                if name.endswith("_ref"):
                    continue
                # Each record can be decompressed independently on a phone.
                encoded = zlib.compress(raw[name].astype('<i2').tobytes(), level=9)
                pack['records'][cpu + '/' + name] = {
                    'data': base64.b64encode(encoded).decode('ascii'),
                    'ref': raw[name + '_ref'].astype(float).round(4).tolist()}
    ui = ROOT / "ui"
    text = (ui/'layout.html').read_text(encoding='utf-8')
    text = text.replace("/*STYLE*/", (ui/'theme.css').read_text(encoding='utf-8'))
    text = text.replace("__PAYLOAD__", json.dumps(pack, separators=(',', ':')))
    text = text.replace("/*LOGIC*/", (ui/'viewer.js').read_text(encoding='utf-8'))
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text, encoding='utf-8')
    print(f"{path} · {len(pack['records'])} runs · {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?', type=Path, default=ROOT/'out/ThermoTrace.html')
    build(parser.parse_args().path)
