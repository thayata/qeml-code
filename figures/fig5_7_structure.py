"""Figs. 5-7 (response_groups.pdf, response_retrieval.pdf, nondata_device.pdf) from scripts/nonlocal_structure.py, nondata_deep.py and device_nonlocal_split.py."""
import os
from pathlib import Path
RES = Path(os.environ.get("QEML_RESULTS", Path(__file__).resolve().parents[1] / "results"))
FIG = Path(os.environ.get("QEML_FIGURES", RES / "figures")); FIG.mkdir(parents=True, exist_ok=True)

import json
import statistics as st
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = FIG
rd = lambda p: json.load(open(p))
structure = rd(RES / "structure/nonlocal_structure_off0.json")
nondata = rd(RES / "nondata/nondata_deep.json")
split = rd(RES / "structure/device_nonlocal_split_off0.json")["scr<0.3"]
devices = ["kawasaki", "kobe"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def finish(fig, axes, name, x=-.02):
    for i, ax in enumerate(np.asarray(axes).flat):
        ax.text(x, 1.04, f"({chr(97 + i)})", transform=ax.transAxes, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / name, bbox_inches="tight"); plt.close(fig)


# Fig. 5
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
groups = ["prot>0.9", "mid", "scr<0.3"]
for d, ax in zip(devices, axes):
    for j, (k, label, color) in enumerate([("own", "Own input", "#999999"),
                                           ("d2", "+ inputs within two edges", "#009E73")]):
        ax.bar(np.arange(3) + (j - .5) * .34, [structure[d][g][f"raw|{k}"] for g in groups], .34,
               color=color, label=label, hatch=["", ".."][j])
    ax.set(title=d.title(), ylim=(0, 1.05), yticks=np.arange(0, 1.01, 0.2), xticks=range(3),
           xticklabels=[r"$|\cos\theta|>0.9$", "Intermediate", r"$|\cos\theta|<0.3$"])
axes[0].set_ylabel("Median $S_{\\mathrm{resp}}$")
fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, ncol=2, loc="lower center",
           bbox_to_anchor=(0.5, 0.98), frameon=False)
finish(fig, axes, "response_groups.pdf")

# Fig. 6
fig, ax = plt.subplots(figsize=(4.5, 3.4))
for d in devices:
    s = structure[d]["scr<0.3"]
    ax.plot(range(5), [s["raw|own"]] + [s[f"raw|d{i}"] for i in range(1, 5)], "o-", label=d.title(),
            color={"kawasaki": "#0072B2", "kobe": "#D55E00"}[d])
ax.set(xlabel="Maximum input graph distance", ylabel="Median $S_{\\mathrm{resp}}$", xticks=range(5), ylim=(0, 0.9))
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "response_retrieval.pdf", bbox_inches="tight"); plt.close(fig)

# Fig. 7
colors = ["#0072B2", "#D55E00"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
for i, (d, c) in enumerate(zip(devices, colors)):
    vals = [nondata[f"{d}|{k}"] for k in ["near", "far", "residual"]]
    axes[0].bar(np.arange(3) + (i - .5) * .34, [st.mean(v) for v in vals], .34,
                yerr=[st.stdev(v) for v in vals], capsize=3, color=c, hatch=["", "//"][i], label=d.title())
axes[0].set(xticks=range(3), xticklabels=["Adjacent\n38 qubits", "Distant\n20 qubits", "Residual\nall 58 qubits"],
            ylabel="Classification accuracy (%)", ylim=(0, 100))
axes[0].legend(fontsize=8)
keys = ["kawasaki_A vs kawasaki_B", "kobe_A vs kobe_B", "kawasaki_A vs kobe_A"]
for i, (suffix, label, c) in enumerate([("loc", "Local", "#0072B2"), ("nl", "Nonlocal", "#D55E00")]):
    axes[1].bar(np.arange(3) + (i - .5) * .34, [split[f"{k} {suffix}"] for k in keys], .34,
                label=label, color=c, hatch=["", "//"][i])
axes[1].set(xticks=range(3), xticklabels=["Within\nKawasaki", "Within\nKobe", "Across\ndevices"],
            ylabel="Median fitted-response correlation", ylim=(0, 1.2), yticks=np.arange(0, 1.01, 0.2))
axes[1].legend(fontsize=8, ncol=2, loc="upper center")
finish(fig, axes, "nondata_device.pdf")
print("wrote Fig. 5-7")
