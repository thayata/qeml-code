"""Fig. S1 (hidden_width.pdf) from scripts/hidden_width.py."""
import os
from pathlib import Path
RES = Path(os.environ.get("QEML_RESULTS", Path(__file__).resolve().parents[1] / "results"))
FIG = Path(os.environ.get("QEML_FIGURES", RES / "figures")); FIG.mkdir(parents=True, exist_ok=True)

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IN = RES / "learning_curve"
OUT = FIG / "hidden_width.pdf"
HS = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(4.5, 3.0))
for dev, lab, c, mk in [("kawasaki", "Kawasaki", "#0072B2", "o"), ("kobe", "Kobe", "#D55E00", "s")]:
    a = np.array([json.load(open(IN / f"hidden_{dev}_{h}.json")) for h in HS])
    ax.errorbar(HS, a.mean(1), a.std(1, ddof=1), color=c, marker=mk, ms=3.5, lw=1, capsize=2, label=lab)
ax.axvline(64, color="#6e7781", lw=0.7, ls=":")
ax.set_xscale("log", base=2); T = [1, 2, 4, 8, 16, 32, 64, 128]; ax.set_xticks(T); ax.set_xticklabels(T); ax.minorticks_off()
ax.set_xlabel("Hidden units"); ax.set_ylabel("Test accuracy (%)")
ax.legend(frameon=False, loc="upper left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT); print("wrote", OUT)
