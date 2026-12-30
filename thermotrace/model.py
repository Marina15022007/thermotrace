"""Causal features and inference for a small, JSON-serializable neural network."""
import json
import numpy as np
from . import ROOT, HISTORY, HORIZON, WIDTH, HEIGHT

FEATURES = ["peak", "peak_minus_3x3", "abs_delta_1", "rise_3", "rise_6",
            "mean_rise_6", "local_rise_3"]


def check_frames(frames):
    frames = np.asarray(frames, dtype=float)
    if frames.ndim != 3 or frames.shape[1:] != (HEIGHT, WIDTH) or not len(frames):
        raise ValueError(f"Expected a non-empty (N,{HEIGHT},{WIDTH}) temperature array")
    if not np.isfinite(frames).all():
        raise ValueError("Temperatures must be finite")
    if frames.min() < -100 or frames.max() > 500:
        raise ValueError("Temperature values outside the supported range in °C")
    return frames


def features(window):
    """The last seven frames end at t. No future pixels or CPU counters."""
    frame = window[-1]
    y, x = np.unravel_index(frame.argmax(), frame.shape)

    def local(f, r):
        return f[max(0, y-r): y+r+1, max(0, x-r): x+r+1].mean()

    peak = frame[y, x]
    near = local(frame, 1)
    return np.array([peak, peak - near, abs(peak - window[-2].max()),
                     max(0., peak - window[-4].max()), max(0., peak - window[-7].max()),
                     max(0., frame.mean() - window[-7].mean()),
                     max(0., near - local(window[-4], 1))])


def samples(frames, ref):
    """Target: maximum full-resolution temperature in frames t+1 … t+6."""
    frames = check_frames(frames)
    if len(frames) <= HISTORY + HORIZON or len(ref) != len(frames):
        raise ValueError("Recording too short or target length mismatch")
    times = range(HISTORY, len(frames) - HORIZON)
    x = np.stack([features(frames[t-HISTORY:t+1]) for t in times])
    y = np.array([max(ref[t+1:t+1+HORIZON]) for t in times])
    return x, y


def weights():
    obj = json.loads((ROOT / "models/networks.json").read_text())
    if obj["features"] != FEATURES or obj["horizon"] != HORIZON:
        raise ValueError("Incompatible model")
    return obj["models"]


def forecast(x, net):
    """Add a learned residual to the current coarse peak."""
    z = (np.asarray(x)[..., 1:] - net["center"]) / net["scale"]
    hidden = np.tanh(z @ net["w"] + net["b"])
    return np.asarray(x)[..., 0] + np.maximum(0., np.expm1(hidden @ net["v"] + net["c"]))


def states(frames, threshold, net=None):
    """Return one decision per frame. A measured crossing always takes priority."""
    a = check_frames(frames)
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    for t, frame in enumerate(a):
        y, x = np.unravel_index(frame.argmax(), frame.shape)
        peak = float(frame[y, x])
        pred = None
        if net is not None and t >= HISTORY:
            pred = float(forecast(features(a[t-HISTORY:t+1]), net))
        status = "limit" if peak >= threshold else (
            "forecast" if pred is not None and pred >= threshold else
            "observe" if pred is None else "below")
        yield dict(frame=t, x=int(x), y=int(y), peak_c=peak,
                   forecast_c=None if pred is None else round(pred, 4), status=status)
