"""SM Sec. S3, zero-step transfer: both processors measured the same 70,000 images directly after
encoding.  Consecutive 70/10/20% split by image ID (fitting/validation/test).  The 98 local
signals are centered in successive 500-image ID blocks and divided by one standard deviation
over the fitting images of the training processor only.  Train on Kawasaki or on Kobe, test on the Kobe test IDs.  3 seeds."""
import json
import numpy as np
import torch
from qdt import readout as P
from qdt.data import results_dir, zero_step, zero_step_labels
from qdt.preprocess import block_center, temporal_split

za = zero_step("kawasaki")[:, :98].astype(np.float32)
zb = zero_step("kobe")[:, :98].astype(np.float32)
yz = zero_step_labels("kobe")
idx = np.arange(70000)
tr, va, te = temporal_split(idx)
res = {}
for label, prep in [("centered", lambda Z: block_center(Z, idx))]:
    A, B = prep(za), prep(zb)
    yy = np.r_[yz, yz]
    dev = np.zeros(len(yy), np.int64)
    P.V, P.R = 98, 1
    for seed in range(3):
        pr = np.random.default_rng(seed).permutation(tr)
        for name, s, off in [("kawasaki->kobe", A[tr].std(), 0), ("kobe->kobe", B[tr].std(), 70000)]:
            Z3 = (np.concatenate([A, B]) / s)[:, None, :]
            torch.manual_seed(seed)
            m = P.fit(P.Readout(), Z3, yy, dev, off + pr, off + va, seed)
            res.setdefault(f"zero_{label}/{name}", []).append(P.accuracy(m, Z3, yy, dev, 70000 + te))
        print(label, seed, {k: round(v[-1], 2) for k, v in res.items() if k.startswith(f"zero_{label}")}, flush=True)
json.dump(res, open(results_dir("transfer") / "transfer_zero_step.json", "w"), indent=1)
