"""Objective quality metrics for speech enhancement.

- PESQ (wideband, ITU-T P.862.2): predicts perceived speech quality on a 1-4.5 scale.
  The standard number reported for VoiceBank+DEMAND.
- STOI: predicts intelligibility, 0-1.
- SI-SDR: scale-invariant signal-to-distortion ratio in dB. A pure signal measure,
  insensitive to overall gain.
"""

import numpy as np


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    n = min(len(reference), len(estimate))
    s, e = reference[:n].astype(np.float64), estimate[:n].astype(np.float64)
    s = s - s.mean()
    e = e - e.mean()
    target = np.dot(e, s) / (np.dot(s, s) + 1e-12) * s
    noise = e - target
    return float(10 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(noise, noise) + 1e-12)))


def pesq_wb(reference: np.ndarray, estimate: np.ndarray, sample_rate: int = 16000) -> float:
    from pesq import pesq

    n = min(len(reference), len(estimate))
    return float(pesq(sample_rate, reference[:n], estimate[:n], "wb"))


def stoi(reference: np.ndarray, estimate: np.ndarray, sample_rate: int = 16000) -> float:
    from pystoi import stoi as _stoi

    n = min(len(reference), len(estimate))
    return float(_stoi(reference[:n], estimate[:n], sample_rate, extended=False))


def all_metrics(reference: np.ndarray, estimate: np.ndarray, sample_rate: int = 16000) -> dict:
    return {
        "pesq": pesq_wb(reference, estimate, sample_rate),
        "stoi": stoi(reference, estimate, sample_rate),
        "si_sdr": si_sdr(reference, estimate),
    }
