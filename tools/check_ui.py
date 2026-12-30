"""Optional Chromium acceptance test for the offline bundle."""
import argparse
import csv
import io
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from thermotrace.data import recordings
from thermotrace.model import states, weights
from thermotrace.__main__ import write_capture


def verify(browser, path, shot):
    page = browser.new_page(viewport=dict(width=1250, height=865), offline=True)
    errors = []
    page.on("pageerror", lambda ex: errors.append(ex))
    page.goto(path.resolve().as_uri())
    page.wait_for_function('document.querySelector("#state").textContent === "Ранний сигнал"')
    if shot:
        page.screenshot(path=str(shot))
    page.click("#next")
    page.click("#next")
    assert page.inner_text("#state") == "Порог достигнут"
    page.click("#pixel")
    page.click("#smooth")
    page.click("#info")
    page.click("#example")
    page.wait_for_function("index===47")
    page.locator("#threshold").focus()
    page.keyboard.press("ArrowRight")
    assert page.inner_text("#state") == "Ниже порога"
    page.keyboard.press("ArrowLeft")
    with page.expect_download() as event:
        page.click("#export")
    lines = list(csv.DictReader(io.StringIO(event.value.path().read_text())))
    assert len(lines) == 100 and lines[47]['status'] == 'forecast'
    nets = weights()
    for cpu in ["i7", "i5"]:
        for workload, (frames, _) in recordings(cpu).items():
            key = cpu + "/" + workload
            page.select_option("#work", key)
            page.wait_for_function("k => record.key === k", arg=key)
            js = page.evaluate("record.stats.map(s=>[s.x,s.y,s.peak,s.pred])")
            py = list(states(frames, 90, nets[workload if cpu == 'i7' else 'all']))
            for a, b in zip(js, py, strict=True):
                assert a[:3] == [b['x'], b['y'], b['peak_c']]
                assert (a[3] is None and b['forecast_c'] is None) or abs(a[3]-b['forecast_c']) <= .000051
    for width in [320, 360, 390, 768, 900, 1300]:
        page.set_viewport_size({"width": width, "height": 855})
        assert page.evaluate("document.documentElement.scrollWidth") == width
    with TemporaryDirectory() as tmp:
        p = Path(tmp)/"raw.csv"
        write_capture(p, [0., .4, .8], frames[:3])
        page.set_input_files("#file", str(p))
        page.wait_for_function("record.key==='custom'")
        assert page.inner_text("#future") == "—"
        p.write_text("invalid")
        page.set_input_files("#file", str(p))
        page.wait_for_selector("#error", state="visible")
    assert not errors, errors
    print("24 recordings and 2400 frames match. Mobile, CSV and playback controls OK.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path)
    parser.add_argument('--html', type=Path, default=ROOT / 'out/ThermoTrace.html')
    args = parser.parse_args()
    with sync_playwright() as p:
        with p.chromium.launch(executable_path=os.getenv("CHROME_PATH")) as chrome:
            verify(chrome, args.html, args.shot)
