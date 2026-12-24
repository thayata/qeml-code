"""SM Secs. S2-S4, S7: sensitivity of the reported results to fixed analysis choices.
Reads the outputs of the runs listed in run_all.sh and prints:
  S2  flagged qubits for noise-ratio limits 1.1-1.3 and 13-17 circuits; median ratios
  S3  fine-tuning and target-only accuracy for 300 / 500 / 1000 steps
  S4  |cos theta| group boundaries and amplitude threshold (nested-model ordering)
  S7  nonlocal-variance threshold and amplitude threshold (response correlations)
  drift with 250 / 500 / 1000-image centering batches (Fig. 3)
usage: python sensitivity_checks.py"""
import json

import numpy as np

from qdt.data import order, results_dir, seven_step

SHOTS = 1e4
rd = lambda sub, f: json.load(open(results_dir(sub) / f))
med = lambda R, k: float(np.median([x[k] for x in R]))
PAIRS = [("kawasaki_A", "kawasaki_B"), ("kobe_A", "kobe_B"), ("kawasaki_A", "kobe_A")]


def noise_ratio(X, I):
    z = X[I]
    return z.std(0) / np.sqrt(np.maximum(np.mean(1 - z ** 2, 0), 1e-12) / SHOTS)


print("== S2: flagged qubits")
for dev in ["kawasaki", "kobe"]:
    X = seven_step(dev)["X"][:, :, :156].astype(np.float64)
    o = order(dev); n = len(o)
    periods = {"before Mar30": o[:31020], "after Mar30": o[31020:]} if dev == "kawasaki" else \
              {"first 20%": o[:n // 5], "last 20%": o[-n // 5:]}
    for name, I in periods.items():
        r = noise_ratio(X, I)
        for t in (1.1, 1.2, 1.3):
            cnt = (r <= t).sum(0)
            print(f"  {dev} {name:12s} ratio<={t}:", {c: [q for q in range(156) if cnt[q] >= c] for c in (13, 15, 17)})
        flagged = [q for q in range(156) if (r <= 1.2).sum(0)[q] >= 15]
        print(f"  {dev} {name:12s} median ratio, flagged:", {q: round(float(np.median(r[:, q])), 2) for q in flagged},
              " all qubits:", round(float(np.median(r)), 2))

print("== S3: training steps (transfer_labeled.py)")
R = {st: rd("excluded/transfer", "transfer_fewlabel_first.json" if st == 500 else f"transfer_fewlabel_first_S{st}.json") for st in (300, 500, 1000)}
for t in ("fullsp", "target"):
    spread = max(np.ptp([np.mean(R[st][k]) for st in R]) for k in R[300] if f"|{t}" in k)
    print(f"  {t}: max change of the mean over 300/500/1000 steps = {spread:.2f} points")

print("== S4: group boundaries and amplitude threshold (median S_resp, split 0)")
for dev in ["kawasaki", "kobe"]:
    rows = rd("structure", f"nonlocal_rows_{dev}_off0.json")
    for lo, hi in [(0.2, 0.9), (0.3, 0.9), (0.4, 0.9), (0.3, 0.8), (0.3, 0.95)]:
        G = {"hi": [x for x in rows if x["cos"] > hi], "mid": [x for x in rows if lo <= x["cos"] <= hi],
             "lo": [x for x in rows if x["cos"] < lo]}
        print(f"  {dev} boundaries {lo}/{hi}: nearby-input gain factor",
              {g: round(med(R, "raw|d2") / med(R, "raw|own"), 1) for g, R in G.items()})
    for tag in ["off0_amp0.05", "off0", "off0_amp0.2"]:
        R = [x for x in rd("structure", f"nonlocal_rows_{dev}_{tag}.json") if x["cos"] < 0.3]
        print(f"  {dev} {tag:13s}", {k: round(med(R, f"raw|{k}"), 3) for k in ["own", "d1", "d2", "d4", "deg2"]})


def agreement(tag, nl=0.1, lo=0.3):
    rows = rd("structure", f"device_nonlocal_rows_{tag}.json")
    R = [x for x in rows if x["cos"] < lo]; N = [x for x in R if x["nl_frac"] >= nl]
    return len(N), {f"{a} vs {b} {p}": round(float(np.nanmedian([z[f"{a}|{b}|{p}"] for z in (R if p == "loc" else N)])), 3)
                    for a, b in PAIRS for p in ("loc", "nl")}


print("== S7: nonlocal-variance and amplitude thresholds (split 0)")
for nl in (0.05, 0.1, 0.2):
    print(f"  nonlocal threshold {nl}:", agreement("off0", nl))
for tag in ["off0_amp0.05", "off0_amp0.2"]:
    print(f"  {tag}:", agreement(tag))
for lo in (0.2, 0.4):
    print(f"  |cos| < {lo}:", agreement("off0", 0.1, lo))

print("== Fig. 3: centering batch size (mean over test blocks)")
for b in (250, 500, 1000):
    r = rd("time_drift", "time_drift.json" if b == 500 else f"time_drift_B{b}.json")
    for dev in ["kawasaki", "kobe"]:
        v = [np.mean(r[k]) for k in r if k.startswith(f"{dev}|T7|centered|")]
        print(f"  batch {b:4d} {dev}: batch centering {np.mean(v):.1f}")
