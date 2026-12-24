"""Fig. 7(b) and SM Sec. S7, Table S6: agreement of fitted responses within and across devices.

Images of each device are split randomly into halves A and B (17,500 each).  Response
functions are fit on each half (ridge, 80/20 split inside the half) and compared on the
common inputs.  Each half is split into fitting and test images before 500-image block
centering, which is applied to each part separately; active sites are chosen from the fitting
images.  Pairs: Kawasaki A vs Kawasaki B, Kobe A vs Kobe B (estimation noise
only) and Kawasaki A vs Kobe A (noise plus device difference, same sample size).

usage: python device_nonlocal_split.py [OFFSET]   (OFFSET shifts every random split seed; 0 = paper)
Cross-device analysis: the union of both devices' excluded qubits is dropped as targets. (QEML_EXCLUDE=1 only)
"""
import json
import sys

import numpy as np

from qdt.config import excluded
from qdt.data import order, pixels, results_dir, seven_step
from qdt.geometry import QUBIT_LIST, coupling_distances, kick_angles
from qdt.preprocess import block_center, block_center_parts, bloch
from qdt.regression import heldout_r2

OFF = int(sys.argv[1]) if len(sys.argv) > 1 else 0
AMP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1   # amplitude-std threshold for sites; 0.1 = paper
TAG = f"off{OFF}" + ("" if AMP == 0.1 else f"_amp{AMP}")
OUT = results_dir("structure")

PAIRS = [("kawasaki_A", "kawasaki_B"), ("kobe_A", "kobe_B"), ("kawasaki_A", "kobe_A")]


def main():
    D = coupling_distances()
    data = np.array(QUBIT_LIST)
    cth = np.abs(np.cos(kick_angles()))
    pix = pixels()
    pooled, halves = {}, {}
    for device in ["kawasaki", "kobe"]:
        m = seven_step(device, "union")
        o = order(device)
        Z, B = m["X"][:, :, QUBIT_LIST].astype(np.float64), bloch(pix[m["ids"]])
        pooled[device] = block_center(B, o)          # common evaluation inputs (no responses used)
        perm = np.random.default_rng(1 + OFF).permutation(len(o))
        for h, idx in [("A", perm[:len(o) // 2]), ("B", perm[len(o) // 2:])]:
            p2 = np.random.default_rng(0 + OFF).permutation(len(idx))
            tr, te = p2[int(0.2 * len(idx)):], p2[:int(0.2 * len(idx))]
            # split first; block-center the fitting and test images of each half separately
            Zh = block_center_parts(Z, o, [idx[tr], idx[te]])[idx]
            Bh = block_center_parts(B, o, [idx[tr], idx[te]])[idx]
            halves[f"{device}_{h}"] = (Zh, Bh, tr, te)
    Ball = np.concatenate([pooled["kawasaki"], pooled["kobe"]])
    # active sites from the fitting images of the four fits only
    Bfit = np.concatenate([Bh[tr] for _, Bh, tr, _ in halves.values()])
    act = np.where(Bfit[:, :, 0].std(0) > AMP)[0]
    rows = []
    for i in act:
        q = data[i]
        if q in excluded(None, "union"):
            continue
        sites = [i] + [j for j in range(98) if j != i and D[q, data[j]] <= 2]
        n = 3 * len(sites)
        iu = np.triu_indices(n)
        local = np.concatenate([np.ones(3, bool), np.zeros(n - 3, bool), (iu[0] < 3) & (iu[1] < 3)])
        basis = lambda B: (lambda L: np.concatenate([L, L[:, iu[0]] * L[:, iu[1]]], 1))(B[:, sites].reshape(len(B), -1))
        Eall = basis(Ball)
        pred = {}
        for h, (Zh, Bh, tr, te) in halves.items():
            E, Y = basis(Bh), Zh[:, :, i]
            _, W = heldout_r2(E, Y, tr, te)
            Ec = Eall - E[tr].mean(0)
            pred[h] = (Ec[:, local] @ W[local], Ec[:, ~local] @ W[~local])
        for r in range(20):
            row = {"cos": float(cth[r, q])}
            fr = [pred[h][1][:, r].var() / (pred[h][0][:, r].var() + pred[h][1][:, r].var() + 1e-12) for h in halves]
            row["nl_frac"] = float(min(fr))
            for x, y in PAIRS:
                for part, p in [("loc", 0), ("nl", 1)]:
                    a_, b_ = pred[x][p][:, r], pred[y][p][:, r]
                    row[f"{x}|{y}|{part}"] = float(np.corrcoef(a_, b_)[0, 1]) if a_.std() > 1e-9 and b_.std() > 1e-9 else np.nan
            rows.append(row)
    out = {}
    for b, sel in {"scr<0.3": lambda c: c < 0.3}.items():
        R = [x for x in rows if sel(x["cos"])]
        N = [x for x in R if x["nl_frac"] >= 0.1]
        out[b] = {"n_nl": len(N)} | {f"{x} vs {y} {part}": round(float(np.nanmedian([z[f'{x}|{y}|{part}'] for z in (R if part == 'loc' else N)])), 3)
                                     for x, y in PAIRS for part in ("loc", "nl")}
    print(json.dumps(out, indent=1))
    json.dump(out, open(OUT / f"device_nonlocal_split_{TAG}.json", "w"), indent=1)
    json.dump(rows, open(OUT / f"device_nonlocal_rows_{TAG}.json", "w"))   # per pair, for threshold checks


if __name__ == "__main__":
    main()
