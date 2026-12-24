"""Fig. 3 and SM Table S1: accuracy on later images.  Per device, train on the earliest 10,000
images in acquisition order (1,000 held out for validation) and test on each later block of
2,500 images.  Features (one common scale):
  T7|raw        seven-step local Z, training mean subtracted ('Fixed preprocessing')
  T7|centered   mean subtracted within 500-image blocks, no labels ('Batch centering')
Excludes that device's shot-noise-only
qubits only with QEML_EXCLUDE=1 (SM Table S1, "Excluded").  3 seeds."""
import json
import sys

import numpy as np
import torch

from qdt import readout as P
from qdt.data import order, results_dir, seven_step
from qdt import preprocess
from qdt.preprocess import block_center

N_TRAIN, BLOCK = 10000, 2500
CB = int(sys.argv[1]) if len(sys.argv) > 1 else 500   # centering batch size; 500 = paper
preprocess.BLOCK = CB
EXCLUDE = "device"   # active only with QEML_EXCLUDE=1 (qdt/config.py)


def main():
    path = results_dir("time_drift") / ("time_drift.json" if CB == 500 else f"time_drift_B{CB}.json")
    res = json.load(open(path)) if path.exists() else {}
    for device in ["kawasaki", "kobe"]:
        m = seven_step(device, EXCLUDE)
        y = m["y"]
        t = m["time"]
        o = order(device)
        pool = o[:N_TRAIN]
        tests = {b: o[b:b + BLOCK] for b in range(N_TRAIN, len(o) - BLOCK + 1, BLOCK)}
        for b, te in tests.items():
            res[f"{device}|date|{b}"] = float(np.median(t[te]))
        T7 = m["X"][:, :, :156].astype(np.float32)
        feats = {"T7|raw": T7 - T7[pool].mean(0), "T7|centered": block_center(T7, o)}
        dev = np.zeros(len(y), np.int64)
        for name, X in feats.items():
            X = ((X - X[pool].mean(0)) / X[pool].std()).astype(np.float32)
            P.R, P.V = X.shape[1], X.shape[2]
            for seed in range(3):
                if len(res.get(f"{device}|{name}|{N_TRAIN}", [])) > seed:
                    continue
                perm = np.random.default_rng(seed).permutation(pool)
                torch.manual_seed(seed)
                model = P.fit(P.Readout(), X, y, dev, perm[1000:], perm[:1000], seed)
                for b, te in tests.items():
                    res.setdefault(f"{device}|{name}|{b}", []).append(P.accuracy(model, X, y, dev, te))
                print(device, name, seed, flush=True)
                json.dump(res, open(path, "w"))
        for b in tests:
            print(f"  {b:6d}  " + "  ".join(f"{n} {np.mean(res[f'{device}|{n}|{b}']):.1f}" for n in feats), flush=True)


if __name__ == "__main__":
    main()
