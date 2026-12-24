"""Figs. 5, 6 and SM Sec. S4, Table S4: structure of the non-local input dependence of
data-qubit <Z_k> (T=7).

Held-out S_resp (ridge, penalty chosen on held-back training images; keys 'raw|<model>') for
data qubits whose amplitude input varies:
  own        own Bloch vector b_k (= distance 0)
  d1..d4     linear in the Bloch vectors of data qubits at graph distance <= d
  deg2       d2 + all products of two components on different or equal qubits
Grouped by |cos theta| of the measured qubit (protected > 0.9, scrambled < 0.3).

usage: python nonlocal_structure.py [OFFSET]   (OFFSET shifts every random split seed; 0 = paper)
With QEML_EXCLUDE=1, each device's flagged qubits are dropped as targets.
"""
import json
import sys
import numpy as np

from qdt.data import order, pixels, results_dir, seven_step
from qdt.geometry import QUBIT_LIST, coupling_distances, kick_angles
from qdt.preprocess import block_center_parts
from qdt.regression import heldout_r2, quad
from qdt.config import excluded

OFF = int(sys.argv[1]) if len(sys.argv) > 1 else 0
AMP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1   # amplitude-std threshold for sites; 0.1 = paper
TAG = f"off{OFF}" + ("" if AMP == 0.1 else f"_amp{AMP}")
OUT = results_dir("structure")


def main():
    D = coupling_distances()
    data = np.array(QUBIT_LIST)
    cth = np.abs(np.cos(kick_angles()))
    res = {}
    for device in ["kawasaki", "kobe"]:
        m = seven_step(device, "device")
        o = order(device)
        Z = m["X"][:, :, :156].astype(np.float64)
        img = pixels()[m["ids"]]
        k = np.arange(98)
        a = np.pi / 2 * img[:, k % 14, 2 * (k // 14)]; f = np.pi * img[:, k % 14, 2 * (k // 14) + 1]
        perm = np.random.default_rng(0 + OFF).permutation(len(Z)); tr, te = perm[7000:], perm[:7000]
        # split first, then block-center training and test images separately
        Zc = block_center_parts(Z, o, [tr, te])
        Bl = block_center_parts(np.stack([np.cos(a), np.sin(a) * np.cos(f), np.sin(a) * np.sin(f)], 2), o, [tr, te])
        act = Bl[tr][:, :, 0].std(0) > AMP                    # active sites from training images only
        flat = lambda idx: Bl[:, idx].reshape(len(Bl), -1)
        rows = []
        for i in np.where(act)[0]:
            q = data[i]
            if q in excluded(device, "device"):
                continue
            Y = Zc[:, :, q]
            dd = D[q, data]
            shell = lambda d: [j for j in range(98) if 0 < dd[j] <= d]
            own = flat([i])
            near2 = shell(2)
            r2 = {"own": heldout_r2(own, Y, tr, te)[0]}
            for d in (1, 2, 3, 4):
                r2[f"d{d}"] = heldout_r2(flat([i] + shell(d)), Y, tr, te)[0]
            r2["deg2"] = heldout_r2(quad(flat([i] + near2)), Y, tr, te)[0]
            for r in range(20):
                rows.append({"cos": float(cth[r, q]), **{f"raw|{n}": float(v[r]) for n, v in r2.items()}})
            print(device, i, flush=True) if i % 20 == 0 else None
        out = {}
        for b, sel in {"prot>0.9": lambda c: c > 0.9, "mid": lambda c: 0.3 <= c <= 0.9,
                       "scr<0.3": lambda c: c < 0.3}.items():
            R = [x for x in rows if sel(x["cos"])]
            out[b] = {"n": len(R)} | {n: round(float(np.median([x[n] for x in R])), 3) for n in rows[0] if n != "cos"}
        res[device] = out
        print(device, json.dumps(out, indent=1), flush=True)
        json.dump(res, open(OUT / f"nonlocal_structure_{TAG}.json", "w"), indent=1)
        json.dump(rows, open(OUT / f"nonlocal_rows_{device}_{TAG}.json", "w"))


if __name__ == "__main__":
    main()
