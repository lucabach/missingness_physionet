"""Data of the page "RQ2 status, 16 Dec" (template.html -> index.html).

    git fetch --all --prune && python results/rq2_status/build_data.py

Reads the committed results (five-model table, RQ3 figure data, planted-habit curves, AUROC at
both hospitals), the branches and pull requests (git, gh) and the label registry, writes
data.json, and puts its compact form into template.html where __DATA__ stands -> index.html.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results"
EXT = RES / "extension_models"
MODELS = ["gru", "grud", "odernn", "transformer", "tcn"]
NAMES = {"gru": "GRU", "grud": "GRU-D", "odernn": "ODE-RNN", "transformer": "Transformer",
         "tcn": "TCN"}  # fmt: skip


def r4(x: float) -> float:
    return round(float(x), 4)


def forest() -> list[dict]:
    """The rows H1-H3 read, five models each (value, lo, hi)."""
    t = pd.read_csv(EXT / "five_models.csv")
    panels = [
        ("M1 mortality", "Δmask, mortality", "H1"),
        ("M1 sepsis h1 pre-onset", "Δmask, sepsis (hospital 1)", "H1"),
        ("M2 mortality p0.1", "M2, mortality", "H2, H3"),
        ("M2 sepsis h1 p0.1", "M2, sepsis (hospital 1)", "H2, H3"),
        ("M4 thinning h1", "M4 thinning loss, sepsis", "H3"),
    ]
    out = []
    for row, title, h in panels:
        sel = t[t["row"] == row].set_index("model")
        out.append(
            {
                "title": title,
                "h": h,
                "v": [[r4(sel.loc[m, k]) for k in ("value", "lo", "hi")] for m in MODELS],
            }
        )
    return out


def planted() -> list[dict]:
    """M3: AUROC lost when the planted HR habit is switched off, by strength (D24, q1 = 0.8)."""
    m = pd.concat([pd.read_csv(RES / "measures.csv"), pd.read_csv(EXT / "measures.csv")])
    m = m[(m["measure"] == "M3_loss_off") & (m["planted_q1"] == 0.8) & (m["test_set"] == "test")]
    m = m[m["planted_rule"].isna()] if "planted_rule" in m else m
    out = []
    for model in MODELS:
        g = m[m["model"] == model]
        row = {"model": model}
        for inputs in ("all", "values"):
            s = g[g["inputs"] == inputs].sort_values("setting")
            row[inputs] = [[float(r["setting"].split("=")[1]), r4(r["value"]), r4(r["lo"]),
                            r4(r["hi"])] for _, r in s.iterrows()]  # fmt: skip
        out.append(row)
    return out


def transfer() -> list[dict]:
    """Sepsis pre-onset AUROC at hospital 1 and 2, mean of seeds 0-2, per model and input."""
    frames = []
    for f in (RES / "runs.csv", EXT / "runs.csv"):
        r = pd.read_csv(f, low_memory=False)
        r = r[(r["data_tag"] == "physionet2019") & (r["perturb"] == "none")
              & (r["subset"] == "pre_onset") & (r["metric"] == "auroc")
              & r["test_set"].isin(["test_hospital1", "test_hospital2"])
              & r["planted_strength"].isna()]  # fmt: skip
        if "view" in r:
            r = r[r["view"].isna() | (r["view"] == "forward_fill")]
        frames.append(r)
    a = pd.concat(frames).groupby(["model", "inputs", "test_set"])["value"].mean()
    return [{"model": m, "inputs": i, "h1": r4(a[(m, i, "test_hospital1")]),
             "h2": r4(a[(m, i, "test_hospital2")])}
            for m in MODELS for i in ("values", "pattern", "all")]  # fmt: skip


def scatter() -> tuple[list[dict], float]:
    d = pd.read_csv(EXT / "gain_vs_shift.csv")
    v = json.loads((EXT / "d31_verdict.json").read_text())
    pts = [{"model": r["model"], "x": [r4(r["delta_mask"]), r4(r["delta_mask_lo"]),
            r4(r["delta_mask_hi"])], "y": [r4(r["c_ff"]), r4(r["c_ff_lo"]), r4(r["c_ff_hi"])]}
           for _, r in d.iterrows()]  # fmt: skip
    rx, ry = d["delta_mask"].rank(), d["c_ff"].rank()
    return pts, round(float(rx.corr(ry)), 2), v


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def branches() -> list[dict]:
    """Remote branches with work not on main, and the pull request of each."""
    prs = json.loads(subprocess.run(
        ["gh", "pr", "list", "--state", "all", "--limit", "50", "--json",
         "number,state,isDraft,headRefName,author,title"],
        cwd=ROOT, capture_output=True, text=True).stdout or "[]")  # fmt: skip
    by_head = {}
    for p in prs:
        by_head.setdefault(p["headRefName"], []).append(p)
    out = []
    for ref in git("branch", "-r", "--format=%(refname:short)").split():
        name = ref.removeprefix("origin/")
        if not ref.startswith("origin/") or name in ("main", "HEAD") or ref == "origin":
            continue
        ahead = int(git("rev-list", "--count", f"origin/main..{ref}") or 0)
        if not ahead:
            continue
        pr = [p for p in by_head.get(name, []) if p["state"] == "OPEN"]
        out.append({"branch": name, "ahead": ahead,
                    "author": git("log", "-1", "--format=%an", ref),
                    "date": git("log", "-1", "--format=%cs", ref),
                    "pr": [{"n": p["number"], "draft": p["isDraft"], "title": p["title"]}
                           for p in pr]})  # fmt: skip
    merged = sum(1 for ref in git("branch", "-r", "--format=%(refname:short)").split()
                 if ref.startswith("origin/") and ref not in ("origin/main", "origin/HEAD")
                 and not int(git("rev-list", "--count", f"origin/main..{ref}") or 0))  # fmt: skip
    return out, merged


def labels() -> list[dict]:
    """Rows of docs/current/labels.md: label, what, note (clashes flagged)."""
    rows, text = [], (ROOT / "docs" / "current" / "labels.md").read_text()
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 4 or cells[0] in ("Label", "---"):
            continue
        strip = lambda s: re.sub(r"[`*]", "", s)  # noqa: E731
        rows.append({"label": strip(cells[0]), "what": strip(cells[1]),
                     "note": strip(cells[3]), "clash": "clash" in cells[3].lower()})  # fmt: skip
    return rows


# Our RQ2 experiments in order; counts and findings as written in the READMEs named in `src`.
OURS = [
    {"when": "30 Nov", "what": "A planted busy-hour testing habit (mortality)", "runs": 90,
     "src": "results/removal_calibration/README.md, 'Result (30 Nov)'",
     "q": "Can the removal check M2 see a model that has learned a testing habit?",
     "a": "No. Even a habit worth 0.17-0.18 AUROC leaves M2 inside its noise."},
    {"when": "2 Dec", "what": "Readout T on new runs (section 10 of plan 2026-11-28)", "runs": 72,
     "src": "results/removal_calibration/README.md, '2 Dec'",
     "q": "Does the change of predicted risk under random removal see the habit?",
     "a": "Yes, rule fixed before the runs: detected at s = 1.25 in all three models."},
    {"when": "7 Dec", "what": "Parts A-C of plan 2026-12-07: pattern-free references, mortality",
     "runs": 72, "src": "results/removal_calibration/README.md, '7 Dec' (parts A-C)",
     "q": "Does the readout hold against a reference that cannot see the pattern?",
     "a": "Yes (C_ff, C_ab). The real models move less than a habit worth 0.005-0.026 AUROC. "
          "M2 stays blind up to 50% removal."},
    {"when": "7 Dec", "what": "Part D: sepsis, thinned to hospital-2 rates", "runs": 36,
     "src": "results/removal_calibration/README.md, part D",
     "q": "What happens to the sepsis risk when hospital-1 patients get hospital-2 test rates?",
     "a": "Predicted odds fall 13-25%, through the pattern, and calibration gets worse."},
    {"when": "16 Dec", "what": "Group thinning (step 2 of plan 2026-12-15)", "runs": 0,
     "src": "results/removal_calibration/README.md, '16 Dec: which tests'",
     "q": "Which tests drive that fall?",
     "a": "The 9 variables whose rates differ most between hospitals (mostly blood gases)."},
    {"when": "16 Dec", "what": "E8: training with random removal", "runs": 18,
     "src": "results/removal_calibration/README.md, '16 Dec: training'",
     "q": "Does training on randomly thinned records remove the shift?",
     "a": "No, by the rules fixed before the runs. AUROC stays the same."},
    {"when": "16 Dec", "what": "A planted sepsis habit (step 5)", "runs": 72,
     "src": "results/removal_calibration/README.md, '16 Dec: a planted sepsis ruler'",
     "q": "How big a habit would explain the sepsis fall?",
     "a": "At most one worth 0.006-0.016 AUROC."},
    {"when": "16 Dec", "what": "E7: our readouts on Transformer and TCN", "runs": 120,
     "src": "results/extension_models/README.md, E7",
     "q": "Do the new architectures react the same way?",
     "a": "Same bound in mortality; the Transformer reacts least of all five, in both tasks."},
    {"when": "16 Dec", "what": "D31: Luca's protocol on Giulio's Transformer and TCN", "runs": 128,
     "src": "results/extension_models/README.md, D31",
     "q": "Luca's predictions H1-H4",
     "a": "H4 holds; H1-H3 do not. No model reacts to state-dependent removal (M2)."},
]  # fmt: skip


def main() -> None:
    pts, rho, verdict = scatter()
    br, merged = branches()
    data = {
        "names": NAMES, "models": MODELS, "forest": forest(), "planted": planted(),
        "transfer": transfer(), "scatter": pts, "rho": rho,
        "holds": {k: verdict[k]["holds"] for k in ("H1", "H2", "H3", "H4")},
        "branches": br, "merged_branches": merged, "labels": labels(), "ours": OURS,
    }  # fmt: skip
    (HERE / "data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    page = (HERE / "template.html").read_text()
    compact = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    (HERE / "index.html").write_text(page.replace("__DATA__", compact))
    print(f"-> {HERE / 'index.html'} ({len(br)} open branches, rho {rho})")


if __name__ == "__main__":
    main()
