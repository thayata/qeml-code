"""Fig. 3 (drift.pdf) from scripts/time_drift.py."""
import os
from pathlib import Path
RES = Path(os.environ.get("QEML_RESULTS", Path(__file__).resolve().parents[1] / "results"))
FIG = Path(os.environ.get("QEML_FIGURES", RES / "figures")); FIG.mkdir(parents=True, exist_ok=True)

import json
import statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

drift = json.load(open(RES / "time_drift" / "time_drift.json"))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
blocks = list(range(10000, 35000, 2500))
methods = [("T7|raw", "Fixed preprocessing"), ("T7|centered", "Batch centering")]
for device, ax in zip(["kawasaki", "kobe"], axes):
    for method, label in methods:
        v = [drift[f"{device}|{method}|{b}"] for b in blocks]
        ax.errorbar([b + 1250 for b in blocks], [st.mean(x) for x in v], yerr=[st.stdev(x) for x in v],
                    marker=".", capsize=2, label=label)
    ax.set(ylim=(50, 97), title=device.title(), xlabel="Measurement-order index (block midpoint)")
axes[0].set_ylabel("Test accuracy (%)")
for label, ax in zip(["(a)", "(b)"], axes):
    ax.text(-0.02, 1.04, label, transform=ax.transAxes, fontweight="bold")
fig.tight_layout()
axes[0].legend(fontsize=7, ncol=1, loc="lower left")
fig.savefig(FIG / "drift.pdf", bbox_inches="tight")
