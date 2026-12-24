"""Sec. IV A and SM Sec. S2: qubits whose seven-step <Z> is consistent with shot
noise only.  For each device, qubit and circuit: image-to-image standard deviation over a period
versus the binomial shot-noise value sqrt(mean(1 - z^2) / shots).  A qubit is noise-only in a
period if the ratio is <= 1.2 in >= 75% (15) of the 20 circuits.  Periods: Kawasaki before / after
the March 30 change (first 31,020 images in acquisition order); Kobe whole campaign and its first /
last 20%.  Uses no exclusion."""
import numpy as np

from qdt.config import EXCLUDED
from qdt.data import order, seven_step
from qdt.geometry import QUBIT_LIST as QL

SHOTS = 1e4


def ratio(X, I):
    z = X[I]
    return z.std(0) / np.sqrt(np.maximum(np.mean(1 - z ** 2, 0), 1e-12) / SHOTS)   # (20, 156)


for dev in ["kawasaki", "kobe"]:
    X = seven_step(dev)["X"][:, :, :156].astype(np.float64)
    o = order(dev); n = len(o)
    periods = {"before Mar30": o[:31020], "after Mar30": o[31020:]} if dev == "kawasaki" else \
              {"all": o, "first 20%": o[:n // 5], "last 20%": o[-n // 5:]}
    print(f"\n===== {dev}   (excluded in qdt/config.py: {EXCLUDED[dev]})")
    for name, I in periods.items():
        r = ratio(X, I); frac = (r <= 1.2).mean(0)
        dead = [q for q in range(156) if frac[q] >= 0.75]
        print("   fraction of circuits at shot noise, top 20:", [(int(q), round(float(frac[q]), 2)) for q in np.argsort(-frac)[:20]])
        print(f" {name:13s} noise-only qubits ({len(dead)}): {dead}   data qubits among them: {[q for q in dead if q in QL]}")
        print(f"   median std/shot over all qubits: {np.median(r):.2f}")
