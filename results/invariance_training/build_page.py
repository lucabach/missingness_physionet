"""Data of the explainer page "Training the testing habit away (E10)" (template.html -> index.html).

    python results/invariance_training/build_page.py

Reads this folder's E10 table and verdict, and from E9 (results/risk_checks/) the values-only
models' AUROC at hospital 1 and at hospital 2 (EtCO2 removed) and the split of the shift into
gaps and mask. Writes page_data.json and puts its compact form into template.html where __DATA__
stands -> index.html. Changes keep their sign: a drop is negative and is drawn going down.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CHECKS = HERE.parent / "risk_checks"
MODELS = ["gru", "grud", "odernn", "transformer", "tcn"]
NAMES = {"gru": "GRU", "grud": "GRU-D", "odernn": "ODE-RNN", "transformer": "Transformer",
         "tcn": "TCN"}  # fmt: skip


def r4(x: float) -> float:
    return round(float(x), 4)


def pct(t: float) -> float:
    """Log-odds change -> % change of the odds."""
    return r4(100 * (math.exp(t) - 1))


def main() -> None:
    t = pd.read_csv(HERE / "e10_summary.csv")
    rows = [{"model": r["model"], "w": float(r["weight"]), "c": r4(r["c_ff"]),
             "odds": pct(r["c_ff"]), "odds_lo": pct(r["c_ff_lo"]), "odds_hi": pct(r["c_ff_hi"]),
             "h1": r4(r["auroc_h1"]), "gain": r4(r["gain"]), "gain_lo": r4(r["gain_lo"]),
             "gain_hi": r4(r["gain_hi"]), "h2": r4(r["auroc_h2"])}
            for _, r in t.iterrows()]  # fmt: skip

    h = pd.read_csv(CHECKS / "e9_h2.csv")
    h = h[(h["subset"] == "pre_onset") & (h["runs"] == "part_d") & (h["variant"] == "ff_values")]
    v1 = h[h["h2"] == "recorded"].groupby("model")["auroc_h1"].mean()
    v2 = h[h["h2"] == "drop_unseen"].groupby("model")["auroc_h2"].mean()
    values = {m: {"h1": r4(v1[m]), "h2": r4(v2[m])} for m in MODELS}

    c = pd.read_csv(CHECKS / "e9_channels.csv")
    c = c[c["subset"] == "all"].pivot(index="model", columns="readout", values="t")
    channels = {m: {k: pct(c.loc[m, k]) for k in ("C_ff", "Cg_ff", "Cm_ff")} for m in MODELS}

    data = {
        "names": NAMES, "models": MODELS, "rows": rows, "values": values, "channels": channels,
        "verdict": json.loads((HERE / "e10_verdict.json").read_text()),
        "date": date.today().isoformat(),
    }  # fmt: skip
    (HERE / "page_data.json").write_text(json.dumps(data, indent=1) + "\n")
    page = (HERE / "template.html").read_text()
    compact = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    (HERE / "index.html").write_text(page.replace("__DATA__", compact))
    print(f"-> {HERE / 'index.html'}")


if __name__ == "__main__":
    main()
