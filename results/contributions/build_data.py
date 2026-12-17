"""Data of the page "Values or Habits?: our three contributions" (template.html -> index.html).

    python results/contributions/build_data.py

Reuses the readers of the overview page (results/overview/build_data.py) for the committed
results of all five models, and adds the checks of plan 2026-12-17 (E9, results/risk_checks/;
E10, results/invariance_training/) when their tables exist. Writes data.json and puts its compact
form into template.html where __DATA__ stands -> index.html. Every change keeps its sign (after
minus before): a drop is negative and the page draws it going down.
"""

from __future__ import annotations

import importlib.util
import json
import math
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent
CHECKS = RES / "risk_checks"
INV = RES / "invariance_training"

spec = importlib.util.spec_from_file_location("overview", RES / "overview" / "build_data.py")
ov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ov)
MODELS, NAMES, r4 = ov.MODELS, ov.NAMES, ov.r4


def pct(t: float) -> float:
    """Log-odds change -> % change of the odds."""
    return r4(100 * (math.exp(t) - 1))


def ranking() -> list[dict] | None:
    """E9: AUROC change under thinning of m and delta only (all hours), paired over patients."""
    f = CHECKS / "e9_ranking.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[(d["setting"] == "thinned_pattern") & (d["subset"] == "all")].set_index("model")
    return [{"model": m, "auroc": [r4(d.loc[m, k]) for k in ("d_auroc", "lo", "hi")]}
            for m in MODELS if m in d.index]  # fmt: skip


def alarms() -> list[dict] | None:
    """E9.4: sensitivity of an alarm set at 80% on clean hospital-1 hours, after thinning of m
    and delta only; forward-fill `all`."""
    f = CHECKS / "e9_alarms.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[d["variant"] == "ff_all"].set_index(["model", "setting"])
    out = []
    for m in MODELS:
        if (m, "thinned_pattern") not in d.index:
            continue
        r = d.loc[(m, "thinned_pattern")]
        h1 = d.loc[(m, "hospital1")]
        vals = pd.read_csv(f).query("model == @m and variant == 'ff_values'").set_index("setting")
        h2 = d.loc[(m, "hospital2_drop_unseen")]
        out.append({"model": m, "base": r4(h1["sensitivity"]), "thin": r4(r["sensitivity"]),
                    "d": [r4(r[k]) for k in ("d_sens", "d_lo", "d_hi")],
                    "d_values": r4(vals.loc["thinned_all", "d_sens"]),
                    "h2_all": [r4(h2[k]) for k in ("sensitivity", "sens_lo", "sens_hi")],
                    "h2_values": [r4(vals.loc["hospital2_drop_unseen", k])
                                  for k in ("sensitivity", "sens_lo", "sens_hi")]})  # fmt: skip
    return out


def seeds() -> dict | None:
    """E9.1: C_ff per training seed (all hours), as % odds."""
    f = CHECKS / "e9_seeds.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[(d["readout"] == "C_ff") & (d["subset"] == "all")]
    return {m: [pct(t) for t in d[d["model"] == m].sort_values("seed")["t"]] for m in MODELS
            if m in set(d["model"])}  # fmt: skip


def channels() -> list[dict] | None:
    """E9.2: the fall of the odds with only the mask, only the gaps, and both thinned."""
    f = CHECKS / "e9_channels.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[d["subset"] == "all"].set_index(["model", "readout"])
    return [{"model": m, **{k: [pct(d.loc[(m, k), c]) for c in ("t", "lo", "hi")]
                            for k in ("C_ff", "Cm_ff", "Cg_ff")}}
            for m in MODELS if (m, "C_ff") in d.index]  # fmt: skip


def etco2() -> dict | None:
    """E9.3: hospital-2 AUROC before onset, as recorded and without EtCO2, mean of seeds."""
    f = CHECKS / "e9_h2.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[(d["subset"] == "pre_onset") & (d["runs"] == "part_d")
          & d["variant"].isin(["ff_all", "ff_values"])]  # fmt: skip
    g = d.groupby(["model", "variant", "h2"])[["auroc_h2", "citl_h2"]].mean()
    out = []
    for m in MODELS:
        for v in ("ff_all", "ff_values"):
            if (m, v, "drop_unseen") in g.index:
                a, b = g.loc[(m, v, "recorded")], g.loc[(m, v, "drop_unseen")]
                out.append({"model": m, "variant": v, "auc": [r4(a["auroc_h2"]), r4(b["auroc_h2"])],
                            "citl": [r4(a["citl_h2"]), r4(b["citl_h2"])]})  # fmt: skip
    v = json.loads((CHECKS / "e9_verdict.json").read_text())
    t = pd.read_csv(CHECKS / "e9_transfer.csv")
    t = t[(t["subset"] == "pre_onset") & (t["runs"] == "part_d")].set_index(["model", "h2"])
    tr = {m: [r4(t.loc[(m, w), "value"]) for w in ("recorded", "drop_unseen")]
          for m in MODELS if (m, "recorded") in t.index}  # fmt: skip
    return {"rows": out, "verdict": v, "transfer": tr}


def invariance() -> dict | None:
    """E10: per model and weight, C_ff (% odds), hospital-1 and hospital-2 AUROC before onset,
    the gain over `values`; and the verdict of rules E10.1-E10.3."""
    f = INV / "e10_summary.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    rows = [{"model": r["model"], "w": float(r["weight"]), "odds": pct(r["c_ff"]),
             "c": r4(r["c_ff"]), "h1": r4(r["auroc_h1"]), "h2": r4(r["auroc_h2"]),
             "gain": r4(r["gain"])}
            for _, r in d.iterrows()]  # fmt: skip
    return {"rows": rows, "verdict": json.loads((INV / "e10_verdict.json").read_text())}


def mortality() -> dict:
    """C_ff of the real mortality models (10% random removal, only m and delta), log-odds."""
    return {r["model"]: r["real"] for r in ov.ruler()}


def background(a: pd.Series) -> dict:
    """Ranges for the "what did not work" cards."""
    rq1 = ov.rq1(a)
    tasks = ("mortality", "sepsis")
    gain = {t: [-r["no_pattern"][0] for r in rq1 if r["task"] == t] for t in tasks}
    tr = ov.transfer(a)
    loss = {i: [t["h1"] - t["h2"] for t in tr if t["inputs"] == i and t["model"] != "tcn"]
            for i in ("values", "all")}  # fmt: skip
    return {
        "gain": {t: [r4(min(v)), r4(max(v))] for t, v in gain.items()},
        "h2_loss": {i: [r4(min(v)), r4(max(v))] for i, v in loss.items()},
    }


def main() -> None:
    a = ov.runs()
    pts, rho = ov.scatter()
    data = {
        "names": NAMES, "models": MODELS, "rq2": ov.rq2_main(a), "m2": ov.m2_blind(),
        "scatter": pts, "rho": rho, "mort": mortality(), "bg": background(a),
        "holds": ov.hypotheses(), "augment": ov.augment(),
        "ranking": ranking(), "alarms": alarms(), "seeds": seeds(), "channels": channels(),
        "etco2": etco2(), "e10": invariance(), "date": date.today().isoformat(),
    }  # fmt: skip
    (HERE / "data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    page = (HERE / "template.html").read_text()
    compact = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    (HERE / "index.html").write_text(page.replace("__DATA__", compact))
    print(f"-> {HERE / 'index.html'}")


if __name__ == "__main__":
    main()
