"""Fig. 4, SM Tables S1 and S2: transfer without target labels, using the same limited target
measurements as transfer_labeled.py (start of the target training period until every digit has
k images; labels unused).
  none          : source readout; target centered and scaled with the statistics of these images.
  moment        : source readout; target mean and capped ratio min(1, sd_src/sd_tgt) from them.
  none_testmask : as 'none', flagged qubits zeroed at evaluation only (SM Table S1).
  lam{l}        : hidden alignment, l = 0, 0.1, 1, 10 (target minibatches from these images).
  cdan          : CDAN (target minibatches from these images).
QEML_EXCLUDE=1 removes the union of flagged qubits in training and evaluation (SM Table S1).
Usage: transfer_unlabeled.py [cheap|all] [K,K,...]   (cheap: none, moment, none_testmask;
paper: 'all 100', check: 'all 50,200').  Seeds 0-2."""
import json
import os
import sys
import numpy as np
import torch
from qdt import readout as P
from qdt import data as D
from qdt import transfer as T
from qdt.config import UNION
from qdt.preprocess import load_centered, temporal_split
from qdt.data import results_dir

PART = sys.argv[1] if len(sys.argv) > 1 else "all"
KS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [50, 100, 200]
EXCL = os.environ.get("QEML_EXCLUDE") == "1"
P.R, P.V, P.H = 20, 156, 64
path = results_dir("transfer") / f"transfer_unlabeled_n_first{'_excl' if EXCL else ''}{os.environ.get('QEML_TAG', '')}.json"
res = json.load(open(path)) if path.exists() else {}
save = lambda: json.dump(res, open(path, "w"), indent=1)
METHODS = ["none", "moment"] + ([] if EXCL else ["none_testmask"]) + \
          ([] if PART == "cheap" else ["lam0.0", "lam0.1", "lam1.0", "lam10.0", "cdan"])

PAIRS = [("kawasaki", "kobe"), ("kobe", "kawasaki")]
if os.environ.get("QEML_PAIR"):                       # run one direction only, e.g. QEML_PAIR=kobe->kawasaki
    PAIRS = [tuple(os.environ["QEML_PAIR"].split("->"))]
for src, tgt in PAIRS:
    Xs, _, ys, _ = load_centered(src, "union")
    Xt, _, yt, ot = load_centered(tgt, "union")
    raw = D.seven_step(tgt, "union")["X"][:, :, :156].astype(np.float64)
    trt, _, tet = temporal_split(ot)
    mus, S = Xs.mean(0), (Xs - Xs.mean(0)).std()
    Fs = ((Xs - mus) / S).astype(np.float32)
    dt, ds = np.zeros(len(yt), np.int64), np.zeros(len(ys), np.int64)
    pre = f"{src}->{tgt}"
    for seed in range(3):
        perm = np.random.default_rng(seed).permutation(len(ys)); nv = len(ys) // 10
        m = None
        for k in KS:
            if all(len(res.get(f"{pre}|{t}|{k}", [])) > seed for t in METHODS):
                continue
            L, _ = T.first_set(ot, yt, k)
            Z = T.center_first(Xt, raw, L)
            sdt = np.maximum(Z[L].std(0), 1e-9)
            Fm = ((Z - Z[L].mean(0)) * np.minimum(1.0, Xs.std(0) / sdt) / S).astype(np.float32)
            Fn_ = ((Z - Z[L].mean(0)) / (Z[L] - Z[L].mean(0)).std()).astype(np.float32)
            add = lambda key, f: res.setdefault(key, []).append(f()) if len(res.get(key, [])) <= seed else None
            if m is None:
                torch.manual_seed(seed)
                m = P.fit(P.Readout(), Fs, ys, ds, perm[nv:], perm[:nv], seed)
            add(f"{pre}|none|{k}", lambda: P.accuracy(m, Fn_, yt, dt, tet))
            add(f"{pre}|moment|{k}", lambda: P.accuracy(m, Fm, yt, dt, tet))
            if not EXCL:
                Fz = Fn_.copy(); Fz[:, :, UNION] = 0
                add(f"{pre}|none_testmask|{k}", lambda: P.accuracy(m, Fz, yt, dt, tet))
            save()
            if PART != "cheap":
                for lam in (0.0, 0.1, 1.0, 10.0):
                    add(f"{pre}|lam{lam}|{k}", lambda: P.accuracy(T.fit_ha(Fs, ys, perm[nv:], perm[:nv], Fm, L, lam, seed), Fm, yt, dt, tet))
                    save()
                add(f"{pre}|cdan|{k}", lambda: P.accuracy(T.fit_cdan(Fs, ys, perm[nv:], perm[:nv], Fm, L, seed), Fm, yt, dt, tet))
                save()
            print(pre, k, seed, {t: round(res[f"{pre}|{t}|{k}"][-1], 1) for t in METHODS}, flush=True)
for key, v in res.items():
    print(f"{key:30s} {np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}")
