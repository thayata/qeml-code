"""Fig. S1: hidden-layer width scan (28,000 training images, seeds 0-2, same partitions and
preprocessing as learning_curve.py).  usage: python hidden_width.py DEVICE H"""
import json, sys
import numpy as np
import torch
from qdt import readout as P
from qdt.data import results_dir
from qdt.preprocess import learning_features

device, H = sys.argv[1], int(sys.argv[2]); N = 28000
F, y, _ = learning_features(device, "device"); F = F["T7"]
P.R, P.V, P.H = 20, 156, H
dev = np.zeros(len(y), np.int64); acc = []
for seed in range(3):
    perm = np.random.default_rng(seed).permutation(len(y))
    te, va, pool = perm[:3500], perm[3500:7000], perm[7000:]
    tr = pool[:N]
    X = F - F[tr].mean(0); X = (X / X[tr].std()).astype(np.float32)
    torch.manual_seed(seed)
    m = P.fit(P.Readout(), X, y, dev, tr, va, seed)
    acc.append(P.accuracy(m, X, y, dev, te)); print(device, H, seed, round(acc[-1], 2), flush=True)
json.dump(acc, open(results_dir("learning_curve") / f"hidden_{device}_{H}.json", "w"))
