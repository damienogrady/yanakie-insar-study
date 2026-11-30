"""F4b: binned calibration of ê (withheld |error| vs predicted ê) from f4_ehat_calibration.json.

Usage: f4_ehat_calibration_plot.py JSON OUT_DIR
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import fig_style as st
import matplotlib.pyplot as plt

st.apply()
d = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
fig, axs = plt.subplots(1, 3, figsize=(st.W, 2.9), layout="constrained", sharey=True)
names = {"desc_c0": "desc c0", "desc_c1": "desc c1", "asc_s1b_c0": "asc c0"}
for k, (ax, (tag, c)) in enumerate(zip(axs, d["components"].items(), strict=True)):
    for m, col, mk in (("random", "#0072B2", "o"), ("block", "#E69F00", "s")):
        b = c[m]["bins"]
        ax.plot(
            [x["mean_ehat"] for x in b],
            [x["mean_obs"] for x in b],
            mk + "-",
            color=col,
            ms=3.5,
            lw=1.2,
            label=f"{m} withheld",
        )
    lim = max(x["mean_ehat"] for x in c["block"]["bins"]) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8, label="1:1")
    st.panel_title(ax, "abc"[k], names[tag])
    ax.set_xlabel("predicted ê (mm/yr)")
    ax.text(
        0.97,
        0.04,
        f"n = {c['random']['n_withheld']}\n(block {c['block']['n_withheld']})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=st.FS_NOTE,
    )
axs[0].set_ylabel("observed |error| (mm/yr)")
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, loc="outside lower center", ncol=3, fontsize=st.FS_LEGEND)
st.save(fig, out, "F4b_ehat_calibration")
