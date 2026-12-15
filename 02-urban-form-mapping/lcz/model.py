"""Lightweight ensemble with validation-only confidence calibration."""
import numpy as np
from scipy.special import softmax


def probabilities(model, features, temperature=1.0):
    raw = model.predict_proba(np.atleast_2d(features))
    raw = np.clip(raw, 1e-9, 1)
    return softmax(np.log(raw) / temperature, axis=1)


def matrix(mode, radar, optical):
    if mode == "radar":
        return radar
    if mode == "optical":
        return optical
    if mode == "fusion":
        return np.concatenate((radar, optical), axis=-1)
    raise ValueError(f"Unknown sensor mode: {mode}")
