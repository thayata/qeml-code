"""Fig. 2, Table I, SM Sec. S1: learning curves on random partitions.
Seeds 0-2: 3,500 test, 3,500 validation, nested training sets up to 28,000 images.  Features are
centered and scaled with one common scale from the training images only.  Nonlinear readout of
Eq. (4) with H hidden units and a linear classifier, at the training-set sizes reported
in the manuscript (NEED below).
T7ZZ appends the 420 <ZZ> (SM Sec. S1); T7ZZnn only the 176 nearest-neighbour pairs.
Seven-step features exclude that device's shot-noise-only qubits. (QEML_EXCLUDE=1 only)
usage: python learning_curve.py DEVICE FEATURE [H]   FEATURE in T7, T7ZZ, T7ZZnn, zero, exact_zero, pixels"""
import json, sys
import numpy as np
import torch
from torch import nn
from qdt import readout as P
from qdt.data import results_dir
from qdt.preprocess import learning_features

SIZES = [500, 1000, 2000, 5000, 10000, 20000, 28000]
SMALL = [500, 1000, 2000, 28000]
# (feature, head) -> training-set sizes used in the manuscript (Fig. 2, Table I, SM Sec. S1)
NEED = {("T7", "nonlinear"): SIZES, ("T7", "linear"): SIZES,
        ("zero", "nonlinear"): SIZES, ("zero", "linear"): SIZES,
        ("exact_zero", "nonlinear"): SIZES, ("exact_zero", "linear"): [28000],
        ("pixels", "nonlinear"): SIZES, ("pixels", "linear"): SIZES,
        ("T7ZZ", "nonlinear"): SMALL, ("T7ZZ", "linear"): [28000],
        ("T7ZZnn", "nonlinear"): [28000], ("T7ZZnn", "linear"): [28000]}


class Linear(nn.Module):
    def __init__(self, d):
        super().__init__(); self.W = nn.Linear(d, 10)

    def forward(self, x, dev):
        return self.W(x.flatten(1))


device, name = sys.argv[1], sys.argv[2]
H = int(sys.argv[3]) if len(sys.argv) > 3 else 64
feats, y, _ = learning_features(device, "device"); F = feats[name]
P.R, P.V, P.H = F.shape[1], F.shape[2], H
dev = np.zeros(len(y), np.int64)
path = results_dir("learning_curve") / f"lc_{device}_{name}_H{H}.json"
res = json.load(open(path)) if path.exists() else {}
for seed in range(3):
    perm = np.random.default_rng(seed).permutation(len(y))
    te, va, pool = perm[:3500], perm[3500:7000], perm[7000:]
    for n in SIZES:
        if all(n not in NEED[(name, h)] for h in ("nonlinear", "linear")):
            continue
        tr = pool[:n]
        X = F - F[tr].mean(0); X = (X / X[tr].std()).astype(np.float32)   # training images only
        heads = [("nonlinear", lambda: P.Readout()), ("linear", lambda: Linear(X.shape[1] * X.shape[2]))]
        for head, make in heads:
            if n not in NEED[(name, head)]:
                continue
            key = f"{device}|{name}|{head}|{n}"
            if len(res.get(key, [])) > seed:
                continue
            torch.manual_seed(seed)
            m = P.fit(make(), X, y, dev, tr, va, seed)
            res.setdefault(key, []).append(P.accuracy(m, X, y, dev, te))
            print(key, seed, round(res[key][-1], 2), flush=True)
            json.dump(res, open(path, "w"))
