"""SM Sec. S1, linear readout controls (Kawasaki): a linear classifier on the circuit-averaged
spins ('mean': mean over the 20 circuits, then Linear(156,10)) versus one
on the 20 x 156 concatenated spins ('concat').  28,000 training, 3,500 validation and 3,500 test
images per seed (0-2), early stopping on validation.  Features centered with one common scale from
the training images of each seed.  Excludes Kawasaki's shot-noise-only qubits only with QEML_EXCLUDE=1.
"""
import json

import numpy as np
import torch
from torch import nn

from qdt import readout as P
from qdt.data import results_dir, seven_step

OUT = results_dir("linear")


class Mean(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(156, 10)

    def forward(self, x, dev):
        return self.lin(x.mean(1))


class Concat(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(20 * 156, 10)

    def forward(self, x, dev):
        return self.lin(x.flatten(1))


def main():
    torch.set_num_threads(8)
    d = seven_step("kawasaki", "device")
    X = d["X"][:, :, :156].astype(np.float32)
    X0 = X
    y = d["y"]
    dev = np.zeros(len(y), np.int64)
    res = {}
    for seed in range(3):
        idx = np.random.default_rng(seed).permutation(len(y))
        te, va, pool = idx[:3500], idx[3500:7000], idx[7000:]
        tr = pool
        X = (X0 - X0[tr].mean(0)) / (X0[tr] - X0[tr].mean(0)).std()
        for agg, M in [("mean", Mean), ("concat", Concat)]:
            torch.manual_seed(seed)
            model = P.fit(M(), X, y, dev, tr, va, seed)
            res.setdefault(agg, []).append(P.accuracy(model, X, y, dev, te))
            print(agg, seed, f"{res[agg][-1]:.1f}", flush=True)
            json.dump(res, open(OUT / "linear_controls.json", "w"))
    for k, v in res.items():
        print(f"{k:24s} {np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}")


if __name__ == "__main__":
    main()
