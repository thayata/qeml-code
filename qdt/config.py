"""Qubits that recorded little more than shot noise (SM Sec. S2, 'Qubits with little variation beyond shot noise').

A qubit is flagged if, in some part of the campaign, the image-to-image standard deviation of its
seven-step <Z> is at most 1.2 times the binomial shot-noise value in at least 15 of the 20 circuits
(scripts/noise_only_qubits.py).  On Kawasaki, qubits 12 and 19 are also flagged: they met the
criterion in 12 and 7 circuits before the March 30 change and afterwards varied only slowly in
acquisition order.

All results in the manuscript use all 156 qubits.  Set QEML_EXCLUDE=1 to remove the flagged qubits
(that device's set for single-device analyses, the union for cross-device analyses); this gives
the 'Excluded' column of SM Table S1.
"""
import os

EXCLUDED = {
    "kawasaki": [12, 13, 14, 15, 19, 30, 42, 46, 49, 52, 58],
    "kobe": [29, 30, 38, 64],
}
UNION = sorted(set(EXCLUDED["kawasaki"]) | set(EXCLUDED["kobe"]))


def excluded(device, mode):
    """mode: 'device' (that device's set), 'union' (both devices), or None (no exclusion)."""
    if mode is None or os.environ.get("QEML_EXCLUDE") != "1":
        return []
    if mode == "device":
        return EXCLUDED[device]
    if mode == "union":
        return UNION
    raise ValueError(mode)
