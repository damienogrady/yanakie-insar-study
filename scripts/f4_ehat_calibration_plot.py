"""F4b: binned calibration of ê (withheld |error| vs predicted ê) from f4_ehat_calibration.json.

Usage: f4_ehat_calibration_plot.py JSON OUT_DIR
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), constrained_layout=True, sharey=True)
names = {"desc_c0": "desc o45 c0", "desc_c1": "desc o45 c1", "asc_s1b_c0": "asc o126 c0"}
for ax, (tag, c) in zip(axs, d["components"].items(), strict=True):
    for m, col, mk in (("random", "#0072B2", "o"), ("block", "#E69F00", "s")):
        b = c[m]["bins"]
        ax.plot(
            [x["mean_ehat"] for x in b],
            [x["mean_obs"] for x in b],
            mk + "-",
            color=col,
            label=f"{m} withheld (n={c[m]['n_withheld']})",
        )
    lim = max(x["mean_ehat"] for x in c["block"]["bins"]) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8, label="1:1")
    ax.set_title(names[tag], fontsize=9)
    ax.set_xlabel("predicted ê, decile mean [mm/yr]")
    ax.legend(fontsize=6.5)
axs[0].set_ylabel("observed |error| of withheld cell, mean [mm/yr]")
fig.suptitle(
    "F4b  Withheld-cell calibration of the interpolation expected |error| (ê); 100 m data cells",
    fontsize=9,
)
for ext in ("pdf", "png"):
    fig.savefig(out / f"F4b_ehat_calibration.{ext}", dpi=300)
