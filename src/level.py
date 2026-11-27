"""Level-uncertainty band (E1c). Pure functions on arrays; no labels from the horizon being predicted."""
import numpy as np
import pandas as pd

P2A_RESULTS_NOTE = "bias = mean(log pred - log y) on clean (rate-per-mile <= 4) test rows, in percent; negative = under-prediction"


def level_bias_pct(y, pred, out):
    """Signed level bias in percent on clean rows: 100 * mean(log(pred) - log(y)). out = rate-per-mile > 4 flag."""
    y, pred, out = np.asarray(y, float), np.asarray(pred, float), np.asarray(out, bool)
    ok = ~out
    return float(100 * np.mean(np.log(pred[ok]) - np.log(y[ok])))


def level_error_stats(biases_pct) -> dict:
    b = np.asarray(list(biases_pct), float)
    return dict(n=int(len(b)), mean=float(b.mean()), sd=float(b.std(ddof=1)) if len(b) > 1 else float("nan"), min=float(b.min()), max=float(b.max()))


def level_band(pred, stats: dict, k: float = 2.0):
    """Band for the true level around point predictions. Realised level = pred * exp(-bias), bias ~ (mean, sd) from the
    rolling origins. Returns (lo, hi) arrays: pred * exp(-(mean + k sd/100)), pred * exp(-(mean - k sd/100)) with the
    percent-valued mean/sd converted to log units. The band is NOT centred on the point forecast when the mean bias is
    non-zero; it is centred on the bias-corrected level."""
    pred = np.asarray(pred, float)
    m, s = stats["mean"] / 100.0, stats["sd"] / 100.0
    return pred * np.exp(-(m + k * s)), pred * np.exp(-(m - k * s))


def level_error_rms(errors_pct) -> float:
    """Root-mean-square of the signed per-origin level errors (percent). Phase 2C: the December band is symmetric in +-k RMS."""
    e = np.asarray(list(errors_pct), float)
    return float(np.sqrt(np.mean(e ** 2)))


def level_band_rms(pred, rms_pct: float, k: float = 1.0):
    """Symmetric band pred * exp(-+ k * rms/100) around the point line. NOT a forecast interval: it states the historical size of the
    2-month persistence error (RMS over the six rolling origins), nothing more."""
    pred = np.asarray(pred, float)
    return pred * np.exp(-k * rms_pct / 100.0), pred * np.exp(k * rms_pct / 100.0)
