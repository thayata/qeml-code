"""Fig. 4 and SM Tables S2, S3: transfer with a few labeled target images.
k = 50, 100, 200 images per digit.  The target measurements are limited to the start of the
target training period, extended until every digit has k images (qdt.transfer.first_set); the
first k images of each digit are labeled.  These measurements are centered in
max(1, n // 500) consecutive batches, and the target mean and per-feature std (capped ratio
min(1, sd_src/sd_tgt)) or common scale (target only) come from them.  The test period (last 20%)
is centered in 500-image batches.
  fullsp{mu}|k : source readout fine-tuned with an L2-SP penalty (mu = 0.01, 0.1, 1).
  joint|k      : readout trained from scratch on source + labeled target images.
  target|k     : readout trained from scratch on the labeled target images only.
Usage: transfer_labeled.py [STEPS] [K,K,...]  (QEML_EXCLUDE=1 with K=100: SM Table S1; fine-tuning / target-only Adam steps; 500 = paper,
300 and 1000 = step check, joint skipped).  Seeds 0-2."""
import json
import sys
import numpy as np
import torch
from qdt import readout as P
from qdt import data as D
from qdt import transfer as T
from qdt.preprocess import load_centered, temporal_split
from qdt.data import results_dir

P.R, P.V, P.H = 20, 156, 64
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
KS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [50, 100, 200]
path = results_dir("transfer") / ("transfer_fewlabel_first.json" if STEPS == 500 else f"transfer_fewlabel_first_S{STEPS}.json")
res = json.load(open(path)) if path.exists() else {}
save = lambda: json.dump(res, open(path, "w"), indent=1)
METHODS = ("fullsp0.01", "fullsp0.1", "fullsp1.0", "target") + (("joint",) if STEPS == 500 else ())

for src, tgt in [("kawasaki", "kobe"), ("kobe", "kawasaki")]:
    Xs, _, ys, _ = load_centered(src, "union")
    Xt, _, yt, ot = load_centered(tgt, "union")
    raw = D.seven_step(tgt, "union")["X"][:, :, :156].astype(np.float64)
    trt, _, tet = temporal_split(ot)
    mus, S = Xs.mean(0), (Xs - Xs.mean(0)).std()
    Fs = ((Xs - mus) / S).astype(np.float32)
    dt, ds = np.zeros(len(yt), np.int64), np.zeros(len(ys), np.int64)
    pre = f"{src}->{tgt}"
    srcm = {}
    for k in KS:
        L, idx = T.first_set(ot, yt, k)
        assert np.isin(L, trt).all()
        Z = T.center_first(Xt, raw, L)
        sdt = np.maximum(Z[L].std(0), 1e-9)
        Ft = ((Z - Z[L].mean(0)) * np.minimum(1.0, Xs.std(0) / sdt) / S).astype(np.float32)
        Fo = ((Z - Z[L].mean(0)) / (Z[L] - Z[L].mean(0)).std()).astype(np.float32)
        res[f"{pre}|nL|{k}"] = int(len(L))
        for seed in range(3):
            if all(len(res.get(f"{pre}|{t}|{k}", [])) > seed for t in METHODS):
                continue
            add = lambda key, f: res.setdefault(key, []).append(f()) if len(res.get(key, [])) <= seed else None
            perm = np.random.default_rng(seed).permutation(len(ys)); nv = len(ys) // 10
            if seed not in srcm:
                torch.manual_seed(seed)
                srcm[seed] = P.fit(P.Readout(), Fs, ys, ds, perm[nv:], perm[:nv], seed)
            m = srcm[seed]
            for mu in (0.01, 0.1, 1.0):
                add(f"{pre}|fullsp{mu}|{k}", lambda: P.accuracy(T.fullsp(m, Ft, yt, idx, seed, mu, STEPS), Ft, yt, dt, tet))
            if STEPS == 500:
                add(f"{pre}|joint|{k}", lambda: P.accuracy(T.joint(Fs, ys, perm[nv:], perm[:nv], Ft, yt, idx, seed), Ft, yt, dt, tet))
            add(f"{pre}|target|{k}", lambda: P.accuracy(T.train_fixed(Fo, yt, idx, seed, STEPS), Fo, yt, dt, tet))
            save()
            print(pre, k, seed, {t: round(res[f"{pre}|{t}|{k}"][-1], 1) for t in METHODS}, flush=True)
for key, v in res.items():
    if isinstance(v, list):
        print(f"{key:30s} {np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}")
