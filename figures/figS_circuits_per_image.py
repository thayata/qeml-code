"""Fig. S2 (nreal.pdf) from scripts/circuits_per_image.py."""
import os
from pathlib import Path
RES = Path(os.environ.get("QEML_RESULTS", Path(__file__).resolve().parents[1] / "results"))
FIG = Path(os.environ.get("QEML_FIGURES", RES / "figures")); FIG.mkdir(parents=True, exist_ok=True)

import json, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
IN = RES / "learning_curve"
Rs = [1, 2, 5, 10, 20]
rows = [("R{}", "$R$ circuits", "C1", "-")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
for dev, ax in zip(["kawasaki", "kobe"], axes):
    r = json.load(open(IN / f"circuits_per_image_{dev}.json"))
    for key, lab, c, ls in rows:
        v = [r[key.format(R)] for R in Rs]
        ax.errorbar(Rs, [st.mean(x) for x in v], yerr=[st.stdev(x) for x in v], color=c, ls=ls,
                    marker="o", ms=3, capsize=2, label=lab, mfc=c if ls == "-" else "white")
    ax.set(xscale="log", xticks=Rs, xticklabels=Rs, xlabel="Number of circuits, $R$", title=dev.title())
axes[0].set_ylabel("Test accuracy (%)")
for lab, ax in zip(["(a)", "(b)"], axes):
    ax.text(-0.02, 1.04, lab, transform=ax.transAxes, fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "nreal.pdf", bbox_inches="tight")
