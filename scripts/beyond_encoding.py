"""SM Sec. S5: do T=7 features help predict the phase-encoded pixels?

Target: the 98 phase-encoded (odd-column) pixels, which the zero-step local Z does not
contain.  Predictor: hardware zero-step features of the same device and images, plus all
T=7 local Z features (excluded qubits removed).
Gain = held-out R^2(zero + candidates) - R^2(zero + candidates shuffled over images, separately
within the training and test periods).
Ridge regression; temporal split with block centering.
Per-device exclusion: excluded qubits are not candidate features. (QEML_EXCLUDE=1 only)
Three shuffles per device; the gain is their mean.
"""
import json

import numpy as np
from sklearn.linear_model import Ridge

from qdt.config import excluded
from qdt.data import order as acq_order, pixels, results_dir, seven_step, zero_step
from qdt.geometry import QUBIT_LIST, kick_angles
from qdt.preprocess import block_center, temporal_split

OUT = results_dir("beyond_encoding")


def r2(Xtr, Ytr, Xte, Yte):
    pred = Ridge(alpha=1.0).fit(Xtr, Ytr).predict(Xte)
    return 1 - ((Yte - pred) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum()


def main():
    data = np.zeros(156, bool)
    data[QUBIT_LIST] = True
    c = np.abs(np.cos(kick_angles()))
    res = {}
    for device in ["kawasaki", "kobe"]:
        m = seven_step(device, "device")
        ids = m["ids"]
        order = acq_order(device)
        Z7 = block_center(m["X"][:, :, :156].astype(np.float32), order)
        Z0 = block_center(zero_step(device)[ids, :98].astype(np.float32), order)
        pix = pixels()[ids]
        k = np.arange(98)
        Y = pix[:, k % 14, 2 * (k // 14) + 1]
        tr, _, te = temporal_split(order)
        rng = np.random.default_rng(0)
        keep = np.setdiff1d(np.arange(156), excluded(device, "device") or [])
        F = Z7[:, :, keep].reshape(len(ids), -1)
        real = r2(np.hstack([Z0, F])[tr], Y[tr], np.hstack([Z0, F])[te], Y[te])
        gains = []
        for rep in range(3):
            Fs = F.copy()                       # shuffle within the training and test periods
            Fs[tr] = F[rng.permutation(tr)]
            Fs[te] = F[rng.permutation(te)]
            gains.append(real - r2(np.hstack([Z0, Fs])[tr], Y[tr], np.hstack([Z0, Fs])[te], Y[te]))
        res[device] = dict(gain=float(np.mean(gains)), sd=float(np.std(gains)), n_features=int(F.shape[1]))
        print(device, res[device], flush=True)
        json.dump(res, open(OUT / "beyond_encoding_all.json", "w"))

if __name__ == "__main__":
    main()
