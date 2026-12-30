"""Separate future crossings from windows that are already hot."""
import argparse
import csv
import math
from collections import Counter
from . import ROOT, HISTORY, HORIZON, FPS
from .data import recordings


def episodes(cpu, threshold=90.):
    """A crossing must be preceded by a full horizon below threshold on both maps.

    Use only origins that have complete labelled forecast windows. Report lead
    relative to the first fine-map crossing, not device or processing latency.
    """
    with (ROOT / f"docs/{cpu}_predictions.csv").open(newline='') as f:
        by_time = {(r['workload'], int(r['frame'])): r for r in csv.DictReader(f)}
    for name, (frames, ref) in recordings(cpu).items():
        coarse = frames.max(axis=(1, 2))
        for t in range(HISTORY + HORIZON, len(ref) - HORIZON + 1):
            prev = slice(t - HORIZON, t)
            if (ref[t] < threshold or ref[prev].max() >= threshold
                    or coarse[prev].max() >= threshold):
                continue
            leads = {}
            for method in ('linear', 'offset', 'mlp'):
                leads[method] = next((t - k for k in range(t - HORIZON, t)
                                      if float(by_time[name, k][method]) >= threshold), None)
            yield name, t, leads


def audit(cpu, threshold=90.):
    data = recordings(cpu)
    totals = Counter()
    with (ROOT / f"docs/{cpu}_predictions.csv").open(newline='') as f:
        for row in csv.DictReader(f):
            t = int(row['frame'])
            _, ref = data[row["workload"]]
            # The fine map is for scoring only. No model sees it.
            if ref[t] >= threshold or float(row['persistence']) >= threshold:
                continue
            future = float(row['target']) >= threshold
            totals['eligible'] += 1
            totals['positive'] += int(future)
            for model in ('linear', 'offset', 'mlp'):
                alert = float(row[model]) >= threshold
                outcome = ('tp' if alert else 'fn') if future else ('fp' if alert else 'tn')
                totals[model+'_'+outcome] += 1
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=float, default=90.)
    limit = p.parse_args().limit
    if not math.isfinite(limit):
        p.error("Threshold must be finite")
    for cpu in ['i7', 'i5']:
        result = audit(cpu, limit)
        print(f"{cpu}  below limit now: {result['eligible']}  upcoming: {result['positive']}")
        for m in ('linear', 'offset', 'mlp'):
            print(f"  {m:7}  " + "  ".join(f"{k}={result[m+'_'+k]}" for k in ['tp','fn','fp','tn']))
        print("  Crossings after a full horizon below threshold (lead in ms)")
        for name, t, leads in episodes(cpu, limit):
            times = {k: 'miss' if v is None else f'{1000*v/FPS:.1f}' for k, v in leads.items()}
            print(f"    {name} #{t}   " + "  ".join(f"{k}={v}" for k, v in times.items()))


if __name__ == '__main__':
    main()
