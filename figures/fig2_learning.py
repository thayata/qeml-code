"""Fig. 2 (learning.pdf) from scripts/learning_curve.py."""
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

IN = RES / "learning_curve"
OUT = FIG / "learning.pdf"
sizes = [500, 1000, 2000, 5000, 10000, 20000, 28000]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
rows = [("T7", "nonlinear", "$T=7$ local $Z$", "C0", "-"), ("zero", "nonlinear", "Hardware $T=0$", "C1", "-"),
        ("exact_zero", "nonlinear", "Ideal $T=0$", "C2", "-"),
        ("pixels", "nonlinear", "196 pixels", "C3", "-"),
        ("T7", "linear", "$T=7$ local $Z$, linear", "C0", "--"), ("zero", "linear", "Hardware $T=0$, linear", "C1", "--"), ("pixels", "linear", "196 pixels, linear", "C3", "--")]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for device, ax in zip(["kawasaki", "kobe"], axes):
    for feat, kind, label, c, ls in rows:
        r = json.load(open(IN / f"lc_{device}_{feat}_H64.json"))
        v = [r[f"{device}|{feat}|{kind}|{n}"] for n in sizes]
        ax.errorbar(sizes, [st.mean(x) for x in v], yerr=[st.stdev(x) for x in v], color=c, ls=ls,
                    marker="o" if ls == "-" else "s", markersize=3, capsize=2, label=label,
                    mfc=c if ls == "-" else "white")
    ax.set(xscale="log", xlabel="Labeled training images", title=device.title(), ylim=(57, 100))
axes[0].set_ylabel("Test accuracy (%)")
for label, ax in zip(["(a)", "(b)"], axes):
    ax.text(-0.02, 1.04, label, transform=ax.transAxes, fontweight="bold")
fig.tight_layout()
h, l = axes[1].get_legend_handles_labels()
order = [l.index(x) for x in ["196 pixels", "196 pixels, linear", "Ideal $T=0$", "Hardware $T=0$",
                              "Hardware $T=0$, linear", "$T=7$ local $Z$", "$T=7$ local $Z$, linear"]]
axes[1].legend([h[i] for i in order], [l[i] for i in order], fontsize=7, ncol=1, loc="lower right")
fig.savefig(OUT, bbox_inches="tight"); print("wrote", OUT)
