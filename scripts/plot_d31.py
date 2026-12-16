"""D31 figures to share as images (the same data as the page in results/rq2_status/).

    python results/rq2_status/build_data.py && python scripts/plot_d31.py

Writes to results/extension_models/:
- d31_h1_h3.png: Δmask, M2 and the M4 thinning loss of five models (H1-H3);
- d31_h4.png: AUROC lost when the planted HR habit is switched off, by strength (H4);
- d31_transfer.png: sepsis AUROC before onset at hospital 1 and 2, per input variant.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from missingness.paths import REPO_ROOT  # noqa: E402

OUT = REPO_ROOT / "results" / "extension_models"
INK, GREY, MUTED, GRID = "#111111", "#9a9a9a", "#5c5c5c", "#e6e6e6"
NEW = {"transformer", "tcn"}
LABEL = {"all": "all (values + pattern)", "values": "values only", "pattern": "pattern only"}


def style(ax) -> None:
    ax.grid(color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def foot(fig, text: str) -> None:
    fig.text(0.01, 0.01, text, fontsize=8, color=MUTED)


def h1_h3(d: dict) -> None:
    fig, axes = plt.subplots(1, len(d["forest"]), figsize=(15, 3.6), sharey=True)
    ys = list(range(len(d["models"])))[::-1]
    for ax, p in zip(axes, d["forest"], strict=True):
        for y, m, (v, lo, hi) in zip(ys, d["models"], p["v"], strict=True):
            c = INK if m in NEW else GREY
            ax.plot([lo, hi], [y, y], color=c, lw=2)
            ax.plot(v, y, "o", ms=7, color=c, mec="white", mew=1.5)
        ax.axvline(0, color=MUTED, lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(f"{p['title']}  ({p['h']})", fontsize=10, color=INK, loc="left")
        style(ax)
    axes[0].set_yticks(ys, [d["names"][m] for m in d["models"]])
    fig.suptitle("H1-H3 do not hold: the five models differ less than their intervals",
                 fontsize=13, color=INK, x=0.01, ha="left")  # fmt: skip
    foot(fig, "AUROC differences, mean of 3 seeds, 95% patient interval. Black: Transformer, TCN "
         "(D31); grey: core models. M2 at 10% removal; sepsis on hospital 1.")  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(OUT / "d31_h1_h3.png", dpi=160)


def h4(d: dict) -> None:
    fig, axes = plt.subplots(1, len(d["planted"]), figsize=(15, 3.4), sharey=True)
    for ax, r in zip(axes, d["planted"], strict=True):
        for k, c, ls in (("all", INK, "-"), ("values", GREY, "--")):
            ax.plot([p[0] for p in r[k]], [p[1] for p in r[k]], ls, color=c, lw=2, marker="o",
                    ms=4, label=LABEL[k])  # fmt: skip
        ax.set_title(d["names"][r["model"]], fontsize=11, color=INK, loc="left")
        ax.set_xticks([1, 1.1, 1.2], ["s 1", "s 1.1", "s 1.2"])
        style(ax)
    axes[0].set_ylabel("AUROC lost, habit off", color=MUTED)
    axes[0].legend(frameon=False, fontsize=9)
    title = "H4 holds: models that see the pattern pick up a planted habit from s = 1.1"
    fig.suptitle(title, fontsize=13, color=INK, x=0.01, ha="left")
    foot(fig, "Mortality, heart rate kept more often for patients who die (strength s; s = 1 no "
         "habit). Mean of 3 seeds.")  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(OUT / "d31_h4.png", dpi=160)


def transfer(d: dict) -> None:
    fig, axes = plt.subplots(1, len(d["models"]), figsize=(15, 3.4), sharey=True)
    styles = {"all": (INK, "-"), "values": (GREY, "--"), "pattern": (GREY, ":")}
    for ax, m in zip(axes, d["models"], strict=True):
        for t in (t for t in d["transfer"] if t["model"] == m):
            c, ls = styles[t["inputs"]]
            ax.plot([0, 1], [t["h1"], t["h2"]], ls, color=c, lw=2, label=LABEL[t["inputs"]])
        ax.set_title(d["names"][m], fontsize=11, color=INK, loc="left")
        ax.set_xticks([0, 1], ["hospital 1", "hospital 2"])
        style(ax)
    axes[0].set_ylabel("AUROC before onset", color=MUTED)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Not predicted: the TCN's values-only model collapses at hospital 2",
                 fontsize=13, color=INK, x=0.01, ha="left")  # fmt: skip
    foot(fig, "Sepsis models trained at hospital 1 (PhysioNet 2019, Reyna et al. 2020), mean of "
         "3 seeds.")  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(OUT / "d31_transfer.png", dpi=160)


def main() -> None:
    d = json.loads((REPO_ROOT / "results" / "rq2_status" / "data.json").read_text())
    h1_h3(d)
    h4(d)
    transfer(d)
    print(f"-> {OUT}/d31_h1_h3.png, d31_h4.png, d31_transfer.png")


if __name__ == "__main__":
    main()
