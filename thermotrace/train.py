"""Fit and audit compact residual MLPs with complete workloads held out."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import ROOT, HISTORY, HORIZON
from .data import recordings
from .model import FEATURES, forecast, samples


def fit(train):
    x, y = (np.concatenate(a) for a in zip(*train))
    scale = StandardScaler().fit(x[:, 1:])
    model = MLPRegressor(hidden_layer_sizes=(4,), activation="tanh",
                         solver="lbfgs", alpha=1, max_iter=2200,
                         tol=1e-5, random_state=42)
    model.fit(scale.transform(x[:, 1:]), np.log1p(np.maximum(0., y - x[:, 0])))
    fields = [scale.mean_, scale.scale_, model.coefs_[0], model.intercepts_[0],
              model.coefs_[1].ravel(), model.intercepts_[1][0]]
    return {key: np.round(val, 10).tolist()
            for key, val in zip(["center", "scale", "w", "b", "v", "c"], fields)}


def evaluate(y, p, threshold):
    error = p - y
    true, alarm = y >= threshold, p >= threshold
    return dict(mae=round(float(abs(error).mean()), 5),
                rmse=round(float(np.sqrt(np.mean(error**2))), 5),
                p95=round(float(np.percentile(abs(error), 95)), 5),
                tp=int((alarm & true).sum()), fp=int((alarm & ~true).sum()),
                fn=int((~alarm & true).sum()), tn=int((~alarm & ~true).sum()))


def predictions(name, pair, net, train):
    x, target = pair
    pred = forecast(x, net)
    offset = np.mean([np.mean(y - z[:, 0]) for z, y in train])
    for t, (vec, y, p) in enumerate(zip(x, target, pred), start=HISTORY):
        yield dict(workload=name, frame=t, target=y, persistence=vec[0],
                   offset=vec[0] + offset, linear=vec[0] + vec[4], mlp=p)


def run(dest=ROOT, threshold=90.0):
    dest = Path(dest)
    (dest/'models').mkdir(exist_ok=True, parents=True)
    (dest/'docs').mkdir(exist_ok=True, parents=True)
    raw = recordings()
    sets = {k: samples(*v) for k, v in raw.items()}
    nets, rows = {}, []
    with threadpool_limits(limits=1):
        for name, pair in sets.items():
            # Both scaling and learning happen inside the fold.
            train = [s for k, s in sets.items() if k != name]
            nets[name] = fit(train)
            rows.extend(predictions(name, pair, nets[name], train))
        nets["all"] = fit(list(sets.values()))
    data = dict(features=FEATURES, horizon=HORIZON, history=HISTORY, models=nets)
    (dest/'models/networks.json').write_text(json.dumps(data, separators=(",", ":"))+'\n')
    report(rows, list(sets), "i7", threshold, dest)
    # External test on a different processor. Do not fit here.
    extra, rows = recordings("i5"), []
    for name, pair in extra.items():
        rows.extend(predictions(name, samples(*pair), nets["all"], sets.values()))
    report(rows, list(extra), "i5", threshold, dest)


def report(rows, names, cpu, threshold, dest):
    summary = {"threshold_c": threshold, "windows": len(rows), "metrics": {}}
    for name in [*names, "pooled"]:
        group = [r for r in rows if name == "pooled" or r["workload"] == name]
        vals = {key: np.array([r[key] for r in group]) for key in group[0]}
        summary["metrics"][name] = {
            key: evaluate(vals["target"], vals[key], threshold)
            for key in ("persistence", "offset", "linear", "mlp")}
    with (dest / f'docs/{cpu}_predictions.csv').open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    (dest / f'docs/{cpu}_metrics.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(f"{len(rows)} windows across {len(names)} {cpu} held-out workloads")
    print(json.dumps(summary['metrics']['pooled'], indent=2))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    run(p.parse_args().out)
