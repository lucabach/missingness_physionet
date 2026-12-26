"""Figures of the report draft (report/paper/), drawn from the committed result tables only.

    python scripts/paper_figures.py

Figure 1 (E12): change of AUROC, O/E, alarm sensitivity and Brier score when only m and delta of
the hospital-1 sepsis test patients are thinned to hospital-2 rates, five models, 95% patient
intervals. Figure 2 (E13): change of the predicted odds per training seed, five models and the
two clock ablations.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from missingness.paths import REPO_ROOT  # noqa: E402

OUT = REPO_ROOT / "report" / "paper" / "figures"
MODELS = ["gru", "grud", "odernn", "transformer", "tcn"]
NAMES = {"gru": "GRU", "grud": "GRU-D", "odernn": "ODE-RNN", "transformer": "Transformer",
         "tcn": "TCN", "transformer_noclock": "Transf., no clock",
         "gru_clock": "GRU, with clock"}  # fmt: skip
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#222222", "#9c9c9c"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": GREY, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})  # fmt: skip


def figure_metrics() -> None:
    t = pd.read_csv(REPO_ROOT / "results" / "metrics_beyond_auroc" / "sepsis_changes.csv")
    t = t[t["setting"] == "thinned_pattern"]
    auc = pd.read_csv(REPO_ROOT / "results" / "metrics_beyond_auroc" / "sepsis_auroc_changes.csv")
    t = pd.concat([t[t["metric"] != "auroc"], auc.assign(metric="auroc")])
    panels = [("auroc", "AUROC", 1), ("oe", "O/E", 1), ("sensitivity", "alarm recall", 1),
              ("brier", "Brier ($\\times 10^{-4}$)", 1e4)]  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.55), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, (metric, title, k) in zip(axes, panels, strict=True):
        sub = t[t["metric"] == metric].set_index("model").loc[MODELS][["change", "lo", "hi"]] * k
        ax.axvline(0, color=GREY, lw=0.8)
        ax.errorbar(sub["change"], y, xerr=[sub["change"] - sub["lo"], sub["hi"] - sub["change"]],
                    fmt="o", ms=4, color=BLUE, ecolor=BLUE, elinewidth=1.2, capsize=0)  # fmt: skip
        ax.set_title(title, fontsize=8)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [NAMES[m] for m in MODELS])
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(OUT / "fig_metrics.pdf")
    plt.close(fig)


def figure_seeds() -> None:
    r = pd.read_csv(REPO_ROOT / "results" / "architecture_evidence" / "e13_runs.csv")
    arms = MODELS + ["transformer_noclock", "gru_clock"]
    fig, ax = plt.subplots(figsize=(3.25, 2.1))
    rng = np.random.default_rng(0)
    for i, arm in enumerate(arms):
        odds = (np.exp(r.loc[r["arm"] == arm, "C_ff"].to_numpy()) - 1) * 100
        color = BLUE if arm in MODELS else ORANGE
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(odds)), odds, s=10, color=color,
                   edgecolor="white", linewidth=0.4, zorder=3)  # fmt: skip
        ax.hlines(odds.mean(), i - 0.28, i + 0.28, color=INK, lw=1.2, zorder=4)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(4.5, color="#e6e6e6", lw=0.8)
    ax.set_xticks(range(len(arms)), [NAMES[a] for a in arms], fontsize=6.5, rotation=35,
                  ha="right", rotation_mode="anchor")  # fmt: skip
    ax.set_ylabel("odds change (%)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_seeds.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure_metrics()
    figure_seeds()
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
