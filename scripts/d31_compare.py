"""D31 across five architectures: Luca's predictions H1-H4 (PR #12) and the RQ3 figure.

    python scripts/d31_compare.py

Inputs (all committed):
- core models GRU, GRU-D, ODE-RNN: ``results/measures.csv`` (the protocol runs, M1-M4);
- extension models Transformer, TCN: ``results/extension_models/measures.csv``;
- sepsis channel readout C_ff (only m and δ thinned): ``results/removal_calibration/
  sepsis_readout.csv`` (part D) and ``results/extension_models/sepsis_readout_ext.csv`` (E1).

Writes to ``results/extension_models/``: ``five_models.csv`` (the measures H1-H4 use, five
models side by side), ``d31_verdict.json`` (H1-H4, positive or negative), ``gain_vs_shift.csv``
and ``gain_vs_shift.png`` (Δmask against C_ff, exploratory, no verdict).
"""

from __future__ import annotations

import json
from itertools import permutations

import numpy as np
import pandas as pd

from missingness.paths import REPO_ROOT

RESULTS = REPO_ROOT / "results"
FOLDER = RESULTS / "extension_models"
MODELS = ("gru", "grud", "odernn", "transformer", "tcn")
NAMES = {"gru": "GRU", "grud": "GRU-D", "odernn": "ODE-RNN", "transformer": "Transformer",
         "tcn": "TCN"}  # fmt: skip
STRENGTHS = ("s=1.05", "s=1.1", "s=1.2")  # planted HR, D24 (q1 = 0.8)
VLH = ("value", "lo", "hi")
# the protocol's measures of the core models (protocol.md, section 4); the cloud re-run in
# results/rq2_redesign/measures.csv gives the same H1-H4 verdicts (its GRU-D M4 is 0.019)
CORE_MEASURES = RESULTS / "measures.csv"

# (label, measure, data_tag, test_set, subset, setting): the rows H1-H4 read
ROWS = [
    ("M1 mortality", "M1_delta_mask", "physionet2012", "test", "all", ""),
    ("M1 sepsis h1 pre-onset", "M1_delta_mask", "physionet2019", "test_hospital1", "pre_onset", ""),
    ("M1 sepsis h2 pre-onset", "M1_delta_mask", "physionet2019", "test_hospital2", "pre_onset", ""),
    ("M2 mortality p0.1", "M2_state_vs_random", "physionet2012", "test", "all", "p=0.1"),
    ("M2 sepsis h1 p0.1", "M2_state_vs_random", "physionet2019", "test_hospital1", "all", "p=0.1"),
    ("M2 sepsis h1 pre-onset p0.1", "M2_state_vs_random", "physionet2019", "test_hospital1",
     "pre_onset", "p=0.1"),
    ("M4 thinning h1", "M4_thinning", "physionet2019", "test_hospital1", "all", ""),
    ("M4 thinning h1 pre-onset", "M4_thinning", "physionet2019", "test_hospital1", "pre_onset", ""),
    ("M4 transfer h1-h2", "M4_transfer", "physionet2019", "h1-h2", "all", ""),
]  # fmt: skip


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(M1/M2/M4 rows of the forward-fill models, M3 rows of the planted HR design)."""
    ext = pd.read_csv(FOLDER / "measures.csv")
    core = pd.read_csv(CORE_MEASURES)
    if "view" not in core:  # results/measures.csv predates D29: forward fill only
        core["view"] = "forward_fill"
    plain = pd.concat([core[core["planted_q1"].isna()], ext[ext["planted_q1"].isna()]],
                      ignore_index=True)  # fmt: skip
    plain = plain[(plain["view"] == "forward_fill") & (plain["metric"] == "auroc")]
    plain["setting"] = plain["setting"].fillna("")
    m3 = pd.concat([pd.read_csv(RESULTS / "measures.csv"), ext], ignore_index=True)
    m3 = m3[m3["measure"].str.startswith("M3") & (m3["planted_q1"] == 0.8)]
    if "planted_rule" in m3:
        m3 = m3[m3["planted_rule"].isna()]  # the HR rule of D24, not the busy-hour rule
    return plain, m3[(m3["task"] == "mortality") & (m3["test_set"] == "test")]


def five_models(plain: pd.DataFrame, m3: pd.DataFrame) -> pd.DataFrame:
    out = []
    for label, measure, tag, ts, subset, setting in ROWS:
        sel = plain[(plain["measure"] == measure) & (plain["data_tag"] == tag)
                    & (plain["test_set"] == ts) & (plain["subset"] == subset)
                    & (plain["setting"] == setting)]  # fmt: skip
        for _, r in sel.iterrows():
            out.append({"row": label, "model": r["model"]} | {k: r[k] for k in VLH})
    for measure in ("M3_gain", "M3_loss_off"):
        for inputs in ("all", "values"):
            for s in STRENGTHS:
                sel = m3[(m3["measure"] == measure) & (m3["inputs"] == inputs)
                         & (m3["setting"] == s)]  # fmt: skip
                for _, r in sel.iterrows():
                    out.append({"row": f"{measure} {inputs} {s}", "model": r["model"]}
                               | {k: r[k] for k in ("value", "lo", "hi")})  # fmt: skip
    table = pd.DataFrame(out).drop_duplicates(["row", "model"])
    table["model"] = pd.Categorical(table["model"], MODELS, ordered=True)
    return table.sort_values(["row", "model"]).reset_index(drop=True)


def get(table: pd.DataFrame, row: str, model: str) -> dict:
    r = table[(table["row"] == row) & (table["model"] == model)]
    if r.empty:
        raise KeyError(f"{row} / {model}")
    return {k: float(r.iloc[0][k]) for k in ("value", "lo", "hi")}


def verdict(table: pd.DataFrame) -> dict:
    """H1-H4 of PR #12, each with the numbers it rests on."""
    out = {}
    # H1: Transformer Δmask at least as large as the GRU's (point estimates; intervals beside)
    h1 = {}
    for row in ("M1 mortality", "M1 sepsis h1 pre-onset"):
        t, g = get(table, row, "transformer"), get(table, row, "gru")
        h1[row] = {"transformer": t, "gru": g, "holds": t["value"] >= g["value"]}
    out["H1"] = h1 | {"holds": all(v["holds"] for v in h1.values())}
    # H2: Transformer M2 > 0 at p = 0.10 (interval above 0)
    h2 = {}
    for row in ("M2 mortality p0.1", "M2 sepsis h1 p0.1", "M2 sepsis h1 pre-onset p0.1"):
        t = get(table, row, "transformer")
        h2[row] = t | {"above_0": t["lo"] > 0}
    out["H2"] = h2 | {"holds": any(v["above_0"] for v in h2.values())}
    # H3: TCN has the largest M2 of the five, and the largest M4 thinning loss
    h3 = {}
    for row in ("M2 mortality p0.1", "M2 sepsis h1 p0.1", "M4 thinning h1",
                "M4 thinning h1 pre-onset"):  # fmt: skip
        vals = {m: get(table, row, m)["value"] for m in MODELS}
        top = max(vals, key=vals.get)
        h3[row] = {"values": vals, "largest": top, "holds": top == "tcn"}
    out["H3"] = h3 | {"holds": all(v["holds"] for v in h3.values())}
    # H4: `values` ignores the planted habit; `all` picks it up and loses it when switched off
    h4 = {}
    for m in ("gru", "transformer", "tcn"):
        per = {}
        for s in STRENGTHS:
            gv = get(table, f"M3_gain values {s}", m)
            ga = get(table, f"M3_gain all {s}", m)
            la = get(table, f"M3_loss_off all {s}", m)
            per[s] = {
                "values_gain": gv, "all_gain": ga, "all_loss_off": la,
                "values_ignores": gv["lo"] <= 0 <= gv["hi"] or abs(gv["value"]) < 0.002,
                "all_picks_up": ga["lo"] > 0 and la["lo"] > 0,
            }  # fmt: skip
        h4[m] = per
    out["H4"] = h4 | {
        "holds": all(
            h4[m]["s=1.2"]["values_ignores"] and h4[m]["s=1.2"]["all_picks_up"]
            for m in ("transformer", "tcn")
        )
    }
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman's rho and its exact two-sided permutation p-value (small n)."""
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    rho = float(np.corrcoef(rx, ry)[0, 1])
    perms = [float(np.corrcoef(rx, np.array(p))[0, 1]) for p in permutations(ry)]
    p = float(np.mean([abs(r) >= abs(rho) - 1e-12 for r in perms]))
    return rho, p


def gain_vs_shift(table: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Δmask (sepsis, hospital 1, pre-onset) against C_ff under thinning (pre-onset)."""
    readout = pd.concat([pd.read_csv(RESULTS / "removal_calibration" / "sepsis_readout.csv"),
                         pd.read_csv(FOLDER / "sepsis_readout_ext.csv")])  # fmt: skip
    cff = readout[(readout["readout"] == "C_ff") & (readout["subset"] == "pre_onset")]
    rows = []
    for m in MODELS:
        dm = get(table, "M1 sepsis h1 pre-onset", m)
        c = cff[cff["model"] == m].iloc[0]
        rows.append({"model": m, "delta_mask": dm["value"], "delta_mask_lo": dm["lo"],
                     "delta_mask_hi": dm["hi"], "c_ff": c["t"], "c_ff_lo": c["lo"],
                     "c_ff_hi": c["hi"]})  # fmt: skip
    d = pd.DataFrame(rows)
    rho, p = spearman(d["delta_mask"].to_numpy(), d["c_ff"].to_numpy())
    return d, rho, p


def plot(d: pd.DataFrame, rho: float, p: float, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, ink, muted, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.errorbar(d["delta_mask"], d["c_ff"],
                xerr=[d["delta_mask"] - d["delta_mask_lo"], d["delta_mask_hi"] - d["delta_mask"]],
                yerr=[d["c_ff"] - d["c_ff_lo"], d["c_ff_hi"] - d["c_ff"]],
                fmt="o", ms=9, color=blue, ecolor=blue, elinewidth=1.2, capsize=0,
                markeredgecolor="white", markeredgewidth=2)  # fmt: skip
    for _, r in d.iterrows():
        ax.annotate(NAMES[r["model"]], (r["delta_mask"], r["c_ff"]), xytext=(8, 6),
                    textcoords="offset points", fontsize=10, color=ink)  # fmt: skip
    ax.axhline(0, color=muted, lw=1)
    ax.set_xlabel("Δmask: AUROC gain from the pattern (sepsis, hospital 1, pre-onset)", color=muted)
    ax.set_ylabel("C_ff: change of predicted log-odds\nwhen only m and δ are thinned", color=muted)
    ax.grid(color=grid, lw=0.8)
    ax.tick_params(colors=muted)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=12, color=ink, loc="left")
    fig.text(0.01, 0.01, f"Five architectures, mean of seeds 0-2, 95% patient intervals.\n"
             f"Spearman rho = {rho:+.2f} (exact p = {p:.2f}, n = 5). Exploratory (RQ3).",
             fontsize=8, color=muted)  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FOLDER / "gain_vs_shift.png", dpi=160)
    print(f"-> {FOLDER / 'gain_vs_shift.png'}")


def main() -> None:
    plain, m3 = load()
    table = five_models(plain, m3)
    table.to_csv(FOLDER / "five_models.csv", index=False)
    print(table.pivot(index="row", columns="model", values="value").round(4).to_string())
    v = verdict(table)
    (FOLDER / "d31_verdict.json").write_text(json.dumps(v, indent=2) + "\n")
    print({k: v[k]["holds"] for k in v})
    d, rho, p = gain_vs_shift(table)
    d.round(5).to_csv(FOLDER / "gain_vs_shift.csv", index=False)
    print(d.round(4).to_string(), f"\nSpearman rho {rho:+.2f}, exact p {p:.3f}")
    more, larger = ("further", "larger") if rho < 0 else ("less", "smaller")  # rho < 0: more
    if p < 0.05:  # gain, more negative C_ff. With n = 5 only a (near) perfect order gets there
        title = f"Models that gain more from the pattern fall {more} when it is thinned"
    elif abs(rho) >= 0.5:
        title = f"A larger gain from the pattern goes only loosely with a {larger} fall"
    else:
        title = "How much a model gains from the pattern does not say how far it falls"
    plot(d, rho, p, title)


if __name__ == "__main__":
    main()
