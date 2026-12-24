"""Fig. 4, dashed lines ('native training'): readout trained and tested on the same device with
the chronological split (first 70% fitting, next 10% validation, last 20% test), each device
normalized with its own training-period mean and one common scale.  Excludes the union of shot-noise-only qubits only with QEML_EXCLUDE=1.  Seeds 0-2."""
import json
import numpy as np
import torch
from qdt import readout as P
from qdt.data import results_dir
from qdt.preprocess import load_centered, temporal_split

P.R, P.V = 20, 156
res = {}
for d in ["kawasaki", "kobe"]:
    X, _, y, o = load_centered(d, "union")
    tr, va, te = temporal_split(o)
    X = ((X - X[tr].mean(0)) / (X[tr] - X[tr].mean(0)).std()).astype(np.float32)
    dev = np.zeros(len(y), np.int64)
    for s in range(3):
        torch.manual_seed(s)
        m = P.fit(P.Readout(), X, y, dev, np.random.default_rng(s).permutation(tr), va, s)
        res.setdefault(f"native|{d}", []).append(P.accuracy(m, X, y, dev, te))
        print("native", d, s, round(res[f"native|{d}"][-1], 2), flush=True)
json.dump(res, open(results_dir("transfer") / "transfer_native.json", "w"), indent=1)
