"""Fig. 7(a) and SM Sec. S6, Table S5: is the image information on non-data qubits readout
crosstalk or dynamics?

1. Distance: readout on non-data qubits at graph distance 1 from a data qubit versus
   distance >= 2 (crosstalk is dominantly nearest-neighbour).
2. Residual: per realization, the non-data features are regressed linearly on the 98
   data-qubit features of the same circuit (fit on training images only).  Assignment
   crosstalk makes a non-data <Z> linear in its neighbours' <Z>, so the residual carries
   no class information if crosstalk is the source.
Random split; 500-image block centering applied separately to the training, validation and test
images; one common scale from the training images; 3 seeds.
Per-device exclusion: excluded qubits have zero <Z> (no information). (QEML_EXCLUDE=1 only)
"""
import json

import numpy as np
import torch

from qdt import readout as P
from qdt.data import order, results_dir, seven_step
from qdt.geometry import QUBIT_LIST, coupling_distances
from qdt.preprocess import block_center_parts

OUT = results_dir("nondata")


def split(n, seed):
    perm = np.random.default_rng(seed).permutation(n)
    return perm[:3500], perm[3500:7000], perm[7000:]                 # test, validation, training


def run(F, y, res, key, seed):
    """F: features of one seed, block-centered separately within its training, validation and test images."""
    dev = np.zeros(len(y), np.int64)
    P.R, P.V = F.shape[1], F.shape[2]
    te, va, tr = split(len(y), seed)
    Fs = (F / F[tr].std()).astype(np.float32)        # common scale from the training images
    torch.manual_seed(seed)
    acc = P.accuracy(P.fit(P.Readout(), Fs, y, dev, tr, va, seed), Fs, y, dev, te)
    res.setdefault(key, []).append(acc)
    print(key, seed, round(acc, 2), flush=True)


def main():
    path = OUT / "nondata_deep.json"
    res = {}
    D = coupling_distances()
    nd = [q for q in range(156) if q not in QUBIT_LIST]
    dmin = D[np.ix_(nd, QUBIT_LIST)].min(1)
    near = [q for q, d in zip(nd, dmin) if d == 1]
    far = [q for q, d in zip(nd, dmin) if d >= 2]
    print("near", len(near), "far", len(far), "far distances", sorted(dmin[dmin >= 2]))
    for device in ["kawasaki", "kobe"]:
        m = seven_step(device, "device")
        y = m["y"]
        Xraw, o = m["X"][:, :, :156].astype(np.float64), order(device)
        for seed in range(3):
            te, va, tr = split(len(y), seed)
            X = block_center_parts(Xraw, o, [tr, va, te])   # split first, then center each part
            run(X[:, :, near], y, res, f"{device}|near", seed)
            run(X[:, :, far], y, res, f"{device}|far", seed)
            # residual after linear prediction from data-qubit features (training images)
            Xd, Xn = X[:, :, QUBIT_LIST], X[:, :, nd]
            Rn = np.empty_like(Xn)
            for r in range(20):
                A = Xd[tr, r]
                W = np.linalg.solve(A.T @ A + 1e-3 * len(tr) * np.eye(98), A.T @ Xn[tr, r])
                Rn[:, r] = Xn[:, r] - Xd[:, r] @ W
            if seed == 0:
                print(device, "variance left in residual", round(Rn.var() / Xn.var(), 3))
            run(Rn, y, res, f"{device}|residual", seed)
        json.dump(res, open(path, "w"))
    for k, v in res.items():
        print(k, round(np.mean(v), 1), round(np.std(v, ddof=1), 1))


if __name__ == "__main__":
    main()
