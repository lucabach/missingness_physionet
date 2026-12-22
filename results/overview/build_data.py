"""Data of the page "Values or Habits?: what we found so far" (template.html -> index.html).

    git fetch --all --prune && python results/overview/build_data.py

Reads the committed results of all five models, the branches and pull requests (git, gh) and the
label registry, writes data.json, and puts its compact form into template.html where __DATA__
stands -> index.html. Every change is stored with its sign (after minus before), so a drop is
negative and the page draws it going down.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results"
EXT = RES / "extension_models"
CAL = RES / "removal_calibration"
MODELS = ["gru", "grud", "odernn", "transformer", "tcn"]
CORE = MODELS[:3]
NAMES = {"gru": "GRU", "grud": "GRU-D", "odernn": "ODE-RNN", "transformer": "Transformer",
         "tcn": "TCN"}  # fmt: skip


def r4(x: float) -> float:
    return round(float(x), 4)


def neg(v: float, lo: float, hi: float) -> list[float]:
    """A positive loss or gap as a signed change: value, lo, hi of its negative."""
    return [r4(-v), r4(-hi), r4(-lo)]


def runs() -> pd.DataFrame:
    """Plain forward-fill runs of all five models, mean over seeds (and thinning seeds)."""
    frames = []
    for f in (RES / "runs.csv", EXT / "runs.csv"):
        r = pd.read_csv(f, low_memory=False)
        clean = (r["perturb"] == "none") | r["perturb"].str.fullmatch(r"thin_seed\d", na=False)
        r = r[(r["metric"] == "auroc") & r["planted_strength"].isna() & clean]
        if "view" in r:
            r = r[r["view"].isna() | (r["view"] == "forward_fill")]
        frames.append(r)
    r = pd.concat(frames)
    return r.groupby(["data_tag", "model", "inputs", "test_set", "subset"])["value"].mean()


def rq2_main(a: pd.Series) -> list[dict]:
    """Sepsis, hospital 1 thinned to hospital-2 rates: odds change when only the pattern is
    thinned (C_ff, all hours) and the `all` model's AUROC change under thinning (all hours)."""
    files = (CAL / "sepsis_readout.csv", EXT / "sepsis_readout_ext.csv")
    rd = pd.concat([pd.read_csv(f) for f in files])
    c = rd[(rd["readout"] == "C_ff") & (rd["subset"] == "all")].set_index("model")
    pct = lambda t: r4(100 * (math.exp(t) - 1))  # noqa: E731
    out = []
    for m in MODELS:
        k = ("physionet2019", m, "all")
        d_auc = a[(*k, "test_hospital1_thinned", "all")] - a[(*k, "test_hospital1", "all")]
        odds = [pct(c.loc[m, k]) for k in ("t", "lo", "hi")]
        out.append({"model": m, "odds": odds, "auroc": r4(d_auc)})
    return out


def m2_blind() -> list[dict]:
    """Core models, planted busy-hour habit of strength s: AUROC change when the habit is switched
    off (`all` - `values`) and the removal check M2 at 10%, both as signed changes."""
    m = pd.read_csv(CAL / "measures.csv")
    m = m[m["planted_rule"] == "busy_draws"]
    out = []
    for model in CORE:
        g = m[m["model"] == model]
        off = g[(g["measure"] == "M3_loss_off") & (g["inputs"] == "all-values")]
        m2 = g[(g["measure"] == "M2_state_vs_random") & g["setting"].str.endswith(" p=0.1")]
        row = {"model": model, "off": [], "m2": []}
        for _, r in off.iterrows():
            s = float(r["setting"].split("=")[1])
            row["off"].append([s, *neg(r["value"], r["lo"], r["hi"])])
        for _, r in m2.iterrows():
            s = float(r["setting"].split()[0].split("=")[1])
            row["m2"].append([s, *neg(r["value"], r["lo"], r["hi"])])
        row["off"].sort()
        row["m2"].sort()
        out.append(row)
    return out


def ruler() -> list[dict]:
    """Mortality, 10% random removal: C_ff of planted models (s = 1, 1.1, 1.25) and the real one."""
    rc = pd.concat([pd.read_csv(CAL / "readout_confirm.csv"),
                    pd.read_csv(EXT / "readout_confirm_ext.csv")])  # fmt: skip
    rc = rc[(rc["readout"] == "C_ff") & (rc["p"] == 0.1)]
    out = []
    for m in MODELS:
        g = rc[rc["model"] == m].set_index("strength")
        out.append({"model": m,
                    "plant": [[float(s), r4(g.loc[s, "t"]), r4(g.loc[s, "lo"]), r4(g.loc[s, "hi"])]
                              for s in ("1.0", "1.1", "1.25")],
                    "real": [r4(g.loc["real", k]) for k in ("t", "lo", "hi")]})  # fmt: skip
    return out


def rq1(a: pd.Series) -> list[dict]:
    """AUROC change when the pattern is taken away (`values` - `all`) and when the values are
    taken away (`pattern` - `all`); mortality test, sepsis hospital 1 before onset."""
    t = pd.read_csv(EXT / "five_models.csv")
    out = []
    for task, tag, ts, sub, row in (
        ("mortality", "physionet2012", "test", "all", "M1 mortality"),
        ("sepsis", "physionet2019", "test_hospital1", "pre_onset", "M1 sepsis h1 pre-onset"),
    ):
        for m in MODELS:
            auc = {i: a[(tag, m, i, ts, sub)] for i in ("values", "pattern", "all")}
            dm = t[(t["row"] == row) & (t["model"] == m)].iloc[0]
            out.append({"task": task, "model": m, "all": r4(auc["all"]),
                        "no_pattern": neg(dm["value"], dm["lo"], dm["hi"]),
                        "no_values": r4(auc["pattern"] - auc["all"])})  # fmt: skip
    return out


def planted() -> list[dict]:
    """M3 (planted HR habit, D24): AUROC change when the habit is switched off, by strength."""
    m = pd.concat([pd.read_csv(RES / "measures.csv"), pd.read_csv(EXT / "measures.csv")])
    m = m[(m["measure"] == "M3_loss_off") & (m["planted_q1"] == 0.8) & (m["test_set"] == "test")]
    m = m[m["planted_rule"].isna()] if "planted_rule" in m else m
    out = []
    for model in MODELS:
        g = m[m["model"] == model]
        row = {"model": model}
        for inputs in ("all", "values"):
            s = g[g["inputs"] == inputs].sort_values("setting")
            row[inputs] = [[float(r["setting"].split("=")[1]), *neg(r["value"], r["lo"], r["hi"])]
                           for _, r in s.iterrows()]  # fmt: skip
        out.append(row)
    return out


def transfer(a: pd.Series) -> list[dict]:
    """Sepsis before onset: AUROC at hospital 1 and hospital 2 per model and input."""
    return [{"model": m, "inputs": i,
             "h1": r4(a[("physionet2019", m, i, "test_hospital1", "pre_onset")]),
             "h2": r4(a[("physionet2019", m, i, "test_hospital2", "pre_onset")])}
            for m in MODELS for i in ("values", "pattern", "all")]  # fmt: skip


def scatter() -> tuple[list[dict], float]:
    d = pd.read_csv(EXT / "gain_vs_shift.csv")
    pts = [{"model": r["model"], "x": [r4(r["delta_mask"]), r4(r["delta_mask_lo"]),
            r4(r["delta_mask_hi"])], "y": [r4(r["c_ff"]), r4(r["c_ff_lo"]), r4(r["c_ff_hi"])]}
           for _, r in d.iterrows()]  # fmt: skip
    return pts, round(float(d["delta_mask"].rank().corr(d["c_ff"].rank())), 2)


def augment() -> list[dict]:
    """E8: C_ff (sepsis, only the pattern thinned) and hospital-1 AUROC, without and with
    training on randomly thinned records."""
    a = pd.read_csv(CAL / "sepsis_augment.csv").set_index(["arm", "model"])

    def arm(name: str, m: str) -> dict:
        cff = [r4(a.loc[(name, m), k]) for k in ("C_ff", "C_ff_lo", "C_ff_hi")]
        return {"cff": cff, "auroc": r4(a.loc[(name, m), "auroc_all_h1"])}

    return [{"model": m, "none": arm("none", m), "aug": arm("aug", m)} for m in CORE]


def hypotheses() -> dict:
    v = json.loads((EXT / "d31_verdict.json").read_text())
    return {k: v[k]["holds"] for k in ("H1", "H2", "H3", "H4")}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def branches() -> tuple[list[dict], int]:
    """Remote branches with work not on main, with their open pull request."""
    prs = json.loads(subprocess.run(
        ["gh", "pr", "list", "--state", "open", "--json", "number,isDraft,headRefName,title"],
        cwd=ROOT, capture_output=True, text=True).stdout or "[]")  # fmt: skip
    by_head = {p["headRefName"]: p for p in prs}
    out, merged = [], 0
    for ref in git("branch", "-r", "--format=%(refname:short)").split():
        name = ref.removeprefix("origin/")
        if not ref.startswith("origin/") or name in ("main", "HEAD"):
            continue
        ahead = int(git("rev-list", "--count", f"origin/main..{ref}") or 0)
        if not ahead:
            merged += 1
            continue
        p = by_head.get(name)
        pr = {"n": p["number"], "draft": p["isDraft"], "title": p["title"]} if p else None
        out.append({"branch": name, "ahead": ahead, "author": git("log", "-1", "--format=%an", ref),
                    "date": git("log", "-1", "--format=%cs", ref), "pr": pr})  # fmt: skip
    return out, merged


def main() -> None:
    a = runs()
    pts, rho = scatter()
    br, merged = branches()
    data = {
        "names": NAMES, "models": MODELS, "rq2": rq2_main(a), "m2": m2_blind(), "ruler": ruler(),
        "rq1": rq1(a), "planted": planted(), "transfer": transfer(a), "scatter": pts, "rho": rho,
        "augment": augment(), "holds": hypotheses(), "branches": br, "merged": merged,
    }  # fmt: skip
    (HERE / "data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    page = (HERE / "template.html").read_text()
    compact = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    (HERE / "index.html").write_text(page.replace("__DATA__", compact))
    print(f"-> {HERE / 'index.html'}")


if __name__ == "__main__":
    main()
