"""Figure for plan 2026-12-15, step 2.2: where in the risk range thinning moves the sepsis risk.

    python scripts/plot_sepsis_deciles.py   # results/removal_calibration/sepsis_deciles.csv -> .png

Top row: hospital-1 hours in deciles of the clean predicted risk; mean predicted risk of the
forward-fill `all` model, recorded and thinned to hospital-2 rates, next to the observed sepsis
rate. Bottom row: change of the predicted odds under thinning, per decile, `all` and `values`.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from missingness.paths import REPO_ROOT  # noqa: E402

FOLDER = REPO_ROOT / "results" / "removal_calibration"
NAMES = {"gru": "GRU", "grud": "GRU-D", "odernn": "ODE-RNN"}
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def odds_change(clean: pd.Series, thin: pd.Series) -> pd.Series:
    return 100 * ((thin / (1 - thin)) / (clean / (1 - clean)) - 1)


def main() -> None:
    d = pd.read_csv(FOLDER / "sepsis_deciles.csv")
    d = d[d["kind"] == "by_clean_decile"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey="row")
    for j, (model, name) in enumerate(NAMES.items()):
        a = d[(d["model"] == model) & (d["variant"] == "ff_all")].sort_values("bin")
        v = d[(d["model"] == model) & (d["variant"] == "ff_values")].sort_values("bin")
        x = a["bin"] + 1
        top, bottom = axes[0, j], axes[1, j]
        top.plot(x, a["observed"] * 100, "o", ms=6, color=INK, label="observed rate")
        top.plot(x, a["clean"] * 100, "-", lw=2, color=BLUE, label="`all`, recorded")
        top.plot(x, a["thin"] * 100, "--", lw=2, color=BLUE, label="`all`, thinned")
        top.set_yscale("log")
        top.set_title(name, fontsize=12, color=INK)
        bottom.axhline(0, color=MUTED, lw=1)
        bottom.plot(x, odds_change(a["clean"], a["thin"]), "-o", lw=2, ms=5, color=BLUE,
                    label="`all`")  # fmt: skip
        bottom.plot(x, odds_change(v["clean"], v["thin"]), "-o", lw=2, ms=5, color=ORANGE,
                    label="`values`")  # fmt: skip
        bottom.set_xlabel("decile of the recorded predicted risk", color=MUTED)
        for ax in (top, bottom):
            ax.grid(color=GRID, lw=0.8)
            ax.tick_params(colors=MUTED)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_xticks(range(1, 11))
    axes[0, 0].set_ylabel("sepsis risk per hour (%)", color=MUTED)
    axes[1, 0].set_ylabel("change of predicted odds\nunder thinning (%)", color=MUTED)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
    axes[1, 0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Thinning to hospital-2 rates lowers the risk most for the highest-risk hours",
                 fontsize=13, color=INK, x=0.01, ha="left")  # fmt: skip
    fig.text(0.01, 0.005, "Hospital-1 test hours, sepsis, mean of training seeds 0-2 and "
             "thinning seeds 0-2. Forward-fill models trained on hospital 1.",
             fontsize=8, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(FOLDER / "sepsis_deciles.png", dpi=160)
    print(f"-> {FOLDER / 'sepsis_deciles.png'}")


if __name__ == "__main__":
    main()
