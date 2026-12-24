"""Fig. 4 (transfer.pdf) from scripts/transfer_unlabeled.py, transfer_labeled.py and transfer_native.py."""
import os
from pathlib import Path
RES = Path(os.environ.get("QEML_RESULTS", Path(__file__).resolve().parents[1] / "results"))
FIG = Path(os.environ.get("QEML_FIGURES", RES / "figures")); FIG.mkdir(parents=True, exist_ok=True)

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

j = lambda f: json.load(open(RES / "excluded" / "transfer" / f))   # flagged qubits excluded (QEML_EXCLUDE=1 runs)
U = j("transfer_unlabeled_n_first_excl.json")
L, ca = j("transfer_fewlabel_first.json"), j("transfer_native.json")
K = 100   # labeled target images per digit; all methods see the same target measurements
rows = [("Target centering and scaling", lambda p: U[f"{p}|none|{K}"], "none"),
        ("Source scale and capped ratio", lambda p: U[f"{p}|moment|{K}"], "free"),
        (r"Hidden alignment, $\lambda=0$", lambda p: U[f"{p}|lam0.0|{K}"], "free"),
        (r"Hidden alignment, $\lambda=0.1$", lambda p: U[f"{p}|lam0.1|{K}"], "free"),
        (r"Hidden alignment, $\lambda=1$", lambda p: U[f"{p}|lam1.0|{K}"], "free"),
        (r"Hidden alignment, $\lambda=10$", lambda p: U[f"{p}|lam10.0|{K}"], "free"),
        ("CDAN", lambda p: U[f"{p}|cdan|{K}"], "free"),
        (r"Fine-tuning, $\mu=0.01$", lambda p: L[f"{p}|fullsp0.01|{K}"], "lab"),
        (r"Fine-tuning, $\mu=0.1$", lambda p: L[f"{p}|fullsp0.1|{K}"], "lab"),
        (r"Fine-tuning, $\mu=1$", lambda p: L[f"{p}|fullsp1.0|{K}"], "lab"),
        ("Joint training", lambda p: L[f"{p}|joint|{K}"], "lab"),
        ("Target only", lambda p: L[f"{p}|target|{K}"], "lab")]
col = {"none": "0.6", "free": "#4C72B0", "lab": "#DD8452"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
for ax, (p, tgt, title), lab in zip(axes, [("kawasaki->kobe", "kobe", "Kawasaki to Kobe"),
                                          ("kobe->kawasaki", "kawasaki", "Kobe to Kawasaki")], ["(a)", "(b)"]):
    y = np.arange(len(rows))[::-1]
    m = [np.mean(f(p)) for _, f, _ in rows]; s = [np.std(f(p), ddof=1) for _, f, _ in rows]
    ax.barh(y, m, xerr=s, color=[col[c] for *_, c in rows], capsize=2, height=0.7)
    ax.axvline(np.mean(ca[f"native|{tgt}"]), ls="--", c="k", lw=1)
    ax.set(xlim=(65, 92), title=title, xlabel="Test accuracy (%)")
    ax.text(-0.02, 1.04, lab, transform=ax.transAxes, fontweight="bold")
axes[0].set_yticks(np.arange(len(rows))[::-1], [r[0] for r in rows])
fig.tight_layout()
fig.savefig(FIG / "transfer.pdf", bbox_inches="tight")
for p in ["kawasaki->kobe", "kobe->kawasaki"]:
    print(p, [(n, round(np.mean(f(p)), 1), round(np.std(f(p), ddof=1), 1)) for n, f, _ in rows])
print({k: round(np.mean(ca[k]), 2) for k in ["native|kawasaki", "native|kobe"]})
