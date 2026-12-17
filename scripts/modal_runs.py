"""Training and evaluation on Modal CPU containers (removal-check calibration, L3).

    modal run scripts/modal_runs.py::smoke               # one 1-epoch run, end to end
    modal run --detach scripts/modal_runs.py::pilot      # step 3: 8 GRU runs, no M2
    modal run --detach scripts/modal_runs.py::grid --strengths "1 1.25 1.5 2"   # step 4
    modal run --detach scripts/modal_runs.py::specificity  # step 2: removal on planted-HR runs
    modal run scripts/modal_runs.py::measures            # -> results/removal_calibration/
    modal run scripts/modal_runs.py::confirm_smoke       # section 10: one 1-epoch run
    modal run --detach scripts/modal_runs.py::confirm    # section 10: 72 new runs
    modal run scripts/modal_runs.py::confirm_results     # -> results/removal_calibration/
    modal run scripts/modal_runs.py::readout_smoke       # plan 2026-12-07: one 1-epoch add-back run
    modal run --detach scripts/modal_runs.py::readout    # part A: 72 snapshot / add-back runs
    modal run --detach scripts/modal_runs.py::channel_ff # part A: channel arm, forward-fill `all`
    modal run --detach scripts/modal_runs.py::hours_high # part B: whole busy hours 35-50%
    modal run scripts/modal_runs.py::readout_results     # part A -> results/removal_calibration/
    modal run scripts/modal_runs.py::sepsis_smoke        # part D: one 1-epoch sepsis run
    modal run --detach scripts/modal_runs.py::sepsis     # part D: 36 sepsis runs, thinning
    modal run scripts/modal_runs.py::sepsis_results      # part D -> results/removal_calibration/
    modal run --detach scripts/modal_runs.py::groups     # plan 2026-12-15 step 2: group thinning
    modal run scripts/modal_runs.py::groups_results      # step 2 -> results/removal_calibration/
    modal run scripts/modal_runs.py::aug_smoke           # step 3 (E8): one 1-epoch augmented run
    modal run --detach scripts/modal_runs.py::aug        # step 3 (E8): 18 augmented sepsis runs
    modal run scripts/modal_runs.py::aug_results         # step 3 -> results/removal_calibration/
    modal run --detach scripts/modal_runs.py::e9         # E9: mask/gaps channels, drop_unseen
    modal run scripts/modal_runs.py::e9_results --part core --models "gru grud odernn"
    modal run scripts/modal_runs.py::e10_smoke           # E10: one 1-epoch invariance run
    modal run --detach scripts/modal_runs.py::e10 --models "gru grud odernn"   # E10: 27 runs
    modal run scripts/modal_runs.py::e10_results --part core --models "gru grud odernn"
    MODAL_PROFILE=<profile> modal run ...                # choose the workspace per command

Plan 2026-12-17: the core models' sepsis runs are in workspace andreasback2390, Transformer and
TCN (and their D31 runs) in blackdollar23; run E9 and E10 in both, each on its own models.

Plan, steps and costs: docs/plans/2026-11-28/17-16-RemovalCheckCalibration/. No GPU: the
mortality models are small, so each run gets one CPU container (4 cores, 4 GiB).

Code, configs, splits and data/processed/physionet2012 (7 MB) ship with the image. Run folders
live in the volume `missingness-runs` (MISSINGNESS_OUTPUT_DIR=/runs/outputs; volume storage is
free up to 1 TiB a month). Step 2 needs the planted-HR GRU runs in the volume first:
`modal volume put missingness-runs outputs/<run> /outputs/<run>`. Copy run folders back with
`modal volume get missingness-runs /outputs/<run> outputs/`. Delete the volume when the project
ends (it is listed in the plan's status.md). ``--detach`` keeps a batch running if the laptop
loses its connection: each batch runs inside a small orchestrator container on Modal.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
REMOTE = "/repo"
VOLUME_DIR = "/runs"
OUT = f"{VOLUME_DIR}/outputs"
SMOKE_OUT = f"{VOLUME_DIR}/smoke"  # kept apart, so the smoke run never enters a measure
CONFIRM_OUT = f"{VOLUME_DIR}/confirm"  # section 10 (new seeds): kept apart from all earlier runs
SEPSIS_OUT = f"{VOLUME_DIR}/sepsis"  # plan 2026-12-07, part D
PILOT_STRENGTHS = (1.1, 1.25, 1.5, 2.0)
HR_STRENGTHS = ("1", "1.05", "1.1", "1.2")  # E5 / D24 run names, q1 = 0.8
GRID_STRENGTHS = ("1", "1.25", "1.5", "2")  # section 8 grid, busy_draws
# Snapshot widths of the real mortality training data (resolve_snapshot, min_coverage 0.95),
# fixed so that every planted strength sees the same view (plan 2026-12-07, part A).
SNAP_KEEP = {"HR": 4, "BUN": 24, "Creatinine": 24, "HCO3": 24, "HCT": 24, "Na": 24,
             "Platelets": 24, "WBC": 24}  # fmt: skip
VIEWS = {
    "snapshot": ["features=snapshot"],
    "addback": ["features=snapshot", "data.snapshot.pattern=hourly", "data.snapshot.tag=addback"],
}
CHANNEL_ARM = ["--perturb", "random", "--p", "0.1", "--seed", "1", "--channel", "pattern"]

app = modal.App("missingness-calibration")
volume = modal.Volume.from_name("missingness-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install(
        "numpy==2.5.4",
        "pandas==3.1.1",
        "pyarrow==26.0.1",
        "scikit-learn==1.9.1",
        "scipy==1.18.1",
        "torchdiffeq==0.2.5",
        "pyyaml==6.0.3",
        "tqdm==4.66.5",
    )
    .env(
        {
            "PYTHONPATH": f"{REMOTE}/src",
            "PYTHONUNBUFFERED": "1",
            "MISSINGNESS_DATA_DIR": f"{REMOTE}/data",
            "MISSINGNESS_OUTPUT_DIR": OUT,
        }
    )
    .add_local_dir(REPO / "src", f"{REMOTE}/src", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "configs", f"{REMOTE}/configs")
    .add_local_dir(REPO / "splits", f"{REMOTE}/splits")
    .add_local_dir(REPO / "scripts", f"{REMOTE}/scripts", ignore=["**/__pycache__"])
    .add_local_dir(
        REPO / "data" / "processed" / "physionet2012",
        f"{REMOTE}/data/processed/physionet2012",
    )
    .add_local_dir(  # 17 MB, part D of plan 2026-12-07
        REPO / "data" / "processed" / "physionet2019",
        f"{REMOTE}/data/processed/physionet2019",
    )
)
CPU_RUN = {"image": image, "volumes": {VOLUME_DIR: volume}, "cpu": 4, "memory": 4096}


def _run(cmd: list[str], env: dict) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REMOTE, env=env)


def _env(out_dir: str, commit: str) -> dict:
    import os

    return {**os.environ, "MISSINGNESS_OUTPUT_DIR": out_dir, "MISSINGNESS_GIT_COMMIT": commit}


@app.function(**CPU_RUN, timeout=2 * 3600)
def train_and_evaluate(
    model: str, overrides: list[str], commit: str, calibration: bool, out_dir: str = OUT
) -> dict:
    """Train one mortality run (skipped if done), then its standard evaluation."""
    import sys

    from missingness.config import load_config
    from missingness.train import run_name

    experiment = f"configs/experiment/mortality_{model}.yaml"
    name = run_name(load_config(f"{REMOTE}/{experiment}", overrides))
    env = _env(out_dir, commit)
    _run([sys.executable, "-m", "missingness.train", experiment, *overrides, "--skip-done"], env)
    evaluate = [sys.executable, "scripts/evaluate_runs.py", "--runs", name]
    _run(evaluate + (["--calibration"] if calibration else []), env)
    volume.commit()
    metrics = json.loads((Path(out_dir) / name / "metrics.json").read_text())
    return {"run": name, "val_auroc": metrics["val_auroc"], "epochs": metrics["epochs"]}


@app.function(**CPU_RUN, timeout=2 * 3600)
def evaluate_existing(name: str, commit: str) -> dict:
    """Removal check on a run already in the volume (step 2: the planted-HR runs)."""
    import sys

    volume.reload()
    _run([sys.executable, "scripts/evaluate_runs.py", "--runs", name, "--calibration"],
         _env(OUT, commit))  # fmt: skip
    volume.commit()
    return {"run": name}


def _with_widths(experiment: str, overrides: list[str]) -> list[str]:
    """Mortality snapshot runs get the fixed widths (SNAP_KEEP, 0 = hidden) for every variable;
    sepsis runs (no plant) keep the coverage rule."""
    if "features=snapshot" not in overrides or "mortality_" not in experiment:
        return overrides
    from missingness.config import load_config

    names = load_config(experiment, overrides)["data"]["variables"]
    widths = ", ".join(f"{v}: {SNAP_KEEP.get(v, 0)}" for v in names)
    return [*overrides, f"data.snapshot.widths={{{widths}}}"]


@app.function(**CPU_RUN, timeout=2 * 3600)
def train_and_shift(
    model: str, overrides: list[str], commit: str, out_dir: str, channel: bool = False
) -> dict:
    """Section 10: train one run (skipped if done), random removal seed 1, rule off seed 1.
    ``channel``: also the channel arm (m and delta only) at p = 0.10 (plan 2026-12-07)."""
    import sys

    from missingness.config import load_config
    from missingness.train import run_name

    experiment = f"configs/experiment/mortality_{model}.yaml"
    overrides = _with_widths(f"{REMOTE}/{experiment}", overrides)
    cfg = load_config(f"{REMOTE}/{experiment}", overrides)
    name, env = run_name(cfg), _env(out_dir, commit)
    _run([sys.executable, "-m", "missingness.train", experiment, *overrides, "--skip-done"], env)
    evaluate = [sys.executable, "-m", "missingness.evaluate", f"{out_dir}/{name}", "--seed", "1"]
    _run([*evaluate, "--perturb", "random", "--p", "0.05", "0.1", "0.15"], env)
    if cfg.get("planted"):
        _run([*evaluate, "--perturb", "planted_off"], env)
    if channel:
        _run([sys.executable, "-m", "missingness.evaluate", f"{out_dir}/{name}", *CHANNEL_ARM], env)
    volume.commit()
    metrics = json.loads((Path(out_dir) / name / "metrics.json").read_text())
    return {"run": name, "val_auroc": metrics["val_auroc"], "epochs": metrics["epochs"]}


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=4, memory=8192, timeout=5 * 3600)
def train_sepsis(
    model: str, overrides: list[str], commit: str, out_dir: str, arms: list, extra: tuple = ()
) -> dict:
    """Part D: train one sepsis run on hospital 1 (skipped if done), thinning seeds 0-2, and the
    channel ``arms`` ('pattern', 'values') of the thinning. ``extra``: more ``evaluate``
    argument lists (e.g. rule off for the planted ruler, plan 2026-12-15 step 5)."""
    import sys

    from missingness.config import load_config
    from missingness.train import run_name

    experiment = f"configs/experiment/sepsis_{model}.yaml"
    name, env = run_name(load_config(f"{REMOTE}/{experiment}", overrides)), _env(out_dir, commit)
    _run([sys.executable, "-m", "missingness.train", experiment, *overrides, "--skip-done"], env)
    evaluate = [sys.executable, "-m", "missingness.evaluate", f"{out_dir}/{name}"]
    thin = ["--perturb", "thin", "--seed", "0", "1", "2"]
    _run([*evaluate, *thin], env)
    for arm in arms:
        _run([*evaluate, *thin, "--channel", arm], env)
    for args in extra:
        _run([*evaluate, *args], env)
    volume.commit()
    metrics = json.loads((Path(out_dir) / name / "metrics.json").read_text())
    return {"run": name, "val_auroc": metrics["val_auroc"], "epochs": metrics["epochs"]}


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=4, memory=8192, timeout=5 * 3600)
def train_only(experiment: str, overrides: list[str], commit: str, out_dir: str) -> dict:
    """Train one run (skipped if done), no evaluation: the D20 tuning runs (plan 2026-12-15)."""
    import sys

    from missingness.config import load_config
    from missingness.train import run_name

    name = run_name(load_config(f"{REMOTE}/{experiment}", overrides))
    _run([sys.executable, "-m", "missingness.train", experiment, *overrides, "--skip-done"],
         _env(out_dir, commit))  # fmt: skip
    volume.commit()
    metrics = json.loads((Path(out_dir) / name / "metrics.json").read_text())
    return {"run": name, "val_auroc": metrics["val_auroc"], "epochs": metrics["epochs"]}


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=4, memory=8192, timeout=6 * 3600)
def train_std(experiment: str, overrides: list[str], commit: str, out_dir: str) -> dict:
    """Train one run (skipped if done), then the standard evaluation (D23) and the whole busy
    hours (D27): D31 for the extension models (plan 2026-12-15, step 4)."""
    import sys

    from missingness.config import load_config
    from missingness.train import run_name

    name, env = run_name(load_config(f"{REMOTE}/{experiment}", overrides)), _env(out_dir, commit)
    _run([sys.executable, "-m", "missingness.train", experiment, *overrides, "--skip-done"], env)
    for flags in ([], ["--hours"]):
        _run([sys.executable, "scripts/evaluate_runs.py", "--runs", name, *flags], env)
    volume.commit()
    metrics = json.loads((Path(out_dir) / name / "metrics.json").read_text())
    return {"run": name, "val_auroc": metrics["val_auroc"], "epochs": metrics["epochs"]}


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=2, memory=4096, timeout=1800)
def pick_table(models: list[str]) -> dict[str, bytes]:
    """D20 choice for the extension models: pick_config.py --write; the changed configs back."""
    import sys

    volume.reload()
    files = {}
    for model in models:
        for task in ("mortality", "sepsis"):
            _run([sys.executable, "scripts/pick_config.py", task, model, "--outputs", OUT,
                  "--write"], _env(OUT, ""))  # fmt: skip
        for task in ("mortality", "sepsis", "sepsis_comparable"):
            f = Path(REMOTE) / "configs" / "experiment" / f"{task}_{model}.yaml"
            files[f"{task}_{model}.yaml"] = f.read_bytes()
    return files


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=8, memory=16384, timeout=4 * 3600)
def ext_table(models: list[str], d31: bool = True, e1: bool = True) -> dict[str, bytes]:
    """D31 tables (runs.csv, measures.csv) and the E7 readouts for the extension models."""
    import sys
    import tempfile

    volume.reload()
    tmp = Path(tempfile.mkdtemp())
    env = _env(OUT, "")
    if d31:
        _run([sys.executable, "scripts/collect_results.py", "--outputs", OUT,
              "--out", str(tmp / "runs.csv")], env)  # fmt: skip
        _run([sys.executable, "scripts/measures.py", "--outputs", OUT,
              "--out", str(tmp / "measures.csv")], env)  # fmt: skip
    if not e1:
        return {f.name: f.read_bytes() for f in tmp.iterdir()}
    for script, folder in (("shift_confirm.py", CONFIRM_OUT), ("readout_confirm.py", CONFIRM_OUT),
                           ("sepsis_readout.py", SEPSIS_OUT)):  # fmt: skip
        _run([sys.executable, f"scripts/{script}", "--outputs", folder, "--out", str(tmp),
              "--models", *models, "--suffix", "_ext"], _env(folder, ""))  # fmt: skip
    return {f.name: f.read_bytes() for f in tmp.iterdir()}


EXT_TABLES = f"{VOLUME_DIR}/tables/extension_models"


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=2, memory=16384, timeout=4 * 3600)
def ext_d31_part(part: str) -> dict[str, bytes]:
    """One part of the D31 tables: `runs` (runs.csv) or a model name (its measures.csv rows).

    measures.py is single-threaded, so the models run in parallel containers. Each part is also
    kept in the volume: a local client that disconnects (laptop asleep) then loses nothing.
    """
    import sys

    volume.reload()
    folder = Path(EXT_TABLES)
    folder.mkdir(parents=True, exist_ok=True)
    env = _env(OUT, "")
    if part == "runs":
        out = folder / "runs.csv"
        _run([sys.executable, "scripts/collect_results.py", "--outputs", OUT,
              "--out", str(out)], env)  # fmt: skip
    else:
        out = folder / f"measures_{part}.csv"
        _run([sys.executable, "scripts/measures.py", "--outputs", OUT, "--out", str(out),
              "--models", part], env)  # fmt: skip
    volume.commit()
    return {out.name: out.read_bytes()}


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=4, memory=8192, timeout=3600)
def ruler_table() -> dict[str, bytes]:
    """Plan 2026-12-15, step 5: scripts/sepsis_ruler.py."""
    return _table("scripts/sepsis_ruler.py")


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=4, memory=8192, timeout=3600)
def sepsis_table() -> dict[str, bytes]:
    """Part D: scripts/sepsis_readout.py on the runs in /runs/sepsis."""
    import sys
    import tempfile

    volume.reload()
    tmp = Path(tempfile.mkdtemp())
    script = [sys.executable, "scripts/sepsis_readout.py"]
    _run([*script, "--outputs", SEPSIS_OUT, "--out", str(tmp)], _env(SEPSIS_OUT, ""))
    return {f.name: f.read_bytes() for f in tmp.iterdir()}


def _table(script: str) -> dict[str, bytes]:
    """Run one analysis script on the runs in /runs/sepsis; return the files it wrote."""
    import sys
    import tempfile

    volume.reload()
    tmp = Path(tempfile.mkdtemp())
    _run([sys.executable, script, "--outputs", SEPSIS_OUT, "--out", str(tmp)],
         _env(SEPSIS_OUT, ""))  # fmt: skip
    return {f.name: f.read_bytes() for f in tmp.iterdir()}


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=4, memory=8192, timeout=3600)
def groups_table() -> dict[str, bytes]:
    """Plan 2026-12-15, step 2: scripts/sepsis_groups.py."""
    return _table("scripts/sepsis_groups.py")


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=4, memory=8192, timeout=3600)
def aug_table() -> dict[str, bytes]:
    """Plan 2026-12-15, step 3: scripts/sepsis_augment.py."""
    return _table("scripts/sepsis_augment.py")


@app.function(**CPU_RUN, timeout=2 * 3600)
def evaluate_more(name: str, args: list[str], commit: str, out_dir: str) -> dict:
    """One more evaluation (``missingness.evaluate`` arguments) of a run already in the volume."""
    import sys

    volume.reload()
    _run([sys.executable, "-m", "missingness.evaluate", f"{out_dir}/{name}", *args],
         _env(out_dir, commit))  # fmt: skip
    volume.commit()
    return {"run": name}


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=4, memory=4096, timeout=3600)
def readout_table() -> dict[str, bytes]:
    """Plan 2026-12-07, part A: scripts/readout_confirm.py on the runs in /runs/confirm."""
    import sys
    import tempfile

    volume.reload()
    tmp = Path(tempfile.mkdtemp())
    script = [sys.executable, "scripts/readout_confirm.py"]
    _run([*script, "--outputs", CONFIRM_OUT, "--out", str(tmp)], _env(CONFIRM_OUT, ""))
    return {f.name: f.read_bytes() for f in tmp.iterdir()}


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=4, memory=4096, timeout=3600)
def confirm_table() -> dict[str, bytes]:
    """Section 10: scripts/shift_confirm.py on the 72 runs."""
    import sys
    import tempfile

    volume.reload()
    tmp = Path(tempfile.mkdtemp())
    script = [sys.executable, "scripts/shift_confirm.py"]
    _run([*script, "--outputs", CONFIRM_OUT, "--out", str(tmp)], _env(CONFIRM_OUT, ""))
    return {f.name: f.read_bytes() for f in tmp.iterdir()}


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=8, memory=8192, timeout=3 * 3600)
def collect_and_measure() -> dict[str, bytes]:
    """runs.csv and measures.csv of every run in the volume."""
    import sys
    import tempfile

    volume.reload()
    tmp = Path(tempfile.mkdtemp())
    env = _env(OUT, "")
    _run([sys.executable, "scripts/collect_results.py", "--outputs", OUT,
          "--out", str(tmp / "runs.csv")], env)  # fmt: skip
    _run([sys.executable, "scripts/measures.py", "--outputs", OUT,
          "--out", str(tmp / "measures.csv")], env)  # fmt: skip
    return {f.name: f.read_bytes() for f in tmp.iterdir()}


def notify(text: str, title: str = "Modal job failed", priority: str = "high") -> None:
    """Phone message on ntfy topic claude-jobs (secret ntfy-claude-jobs). Never raises."""
    import os
    import urllib.request

    try:
        req = urllib.request.Request(
            os.environ["NTFY_URL"],
            data=text[-3500:].encode(),
            headers={"Authorization": f"Bearer {os.environ['NTFY_TOKEN']}", "Title": title,
                     "Priority": priority, "Tags": "warning"},
        )  # fmt: skip
        urllib.request.urlopen(req, timeout=10).close()
    except Exception as e:  # noqa: BLE001
        print(f"ntfy: {e}")


@app.function(
    image=image,
    volumes={VOLUME_DIR: volume},
    cpu=0.25,
    memory=512,
    timeout=6 * 3600,
    secrets=[modal.Secret.from_name("ntfy-claude-jobs")],
)
def batch(label: str, kind: str, jobs: list) -> list[dict]:
    """Run ``jobs`` in parallel containers and write a summary to /runs/batches/<label>.json.
    Failed jobs (or a crash of the batch) send a phone message."""
    import traceback

    try:
        return _batch(label, kind, jobs)
    except Exception:
        notify(f"missingness batch {label}: {traceback.format_exc()}")
        raise


def _batch(label: str, kind: str, jobs: list) -> list[dict]:
    workers = {
        "train": train_and_evaluate,
        "evaluate": evaluate_existing,
        "shift": train_and_shift,
        "more": evaluate_more,
        "sepsis": train_sepsis,
        "only": train_only,
        "std": train_std,
    }
    worker = workers[kind]
    results = []
    for job, res in zip(jobs, worker.starmap(jobs, return_exceptions=True), strict=True):
        ok = isinstance(res, dict)
        results.append(res if ok else {"job": repr(job)[:300], "error": repr(res)[:500]})
    folder = Path(VOLUME_DIR) / "batches"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{label}.json").write_text(json.dumps(results, indent=2))
    volume.commit()
    failed = [r for r in results if "error" in r]
    if failed:
        notify(f"missingness batch {label}: {len(failed)}/{len(results)} jobs failed; first: "
               f"{failed[0]['error'][:600]}")  # fmt: skip
    return results


def _commit() -> str:
    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True)
        return out.stdout.strip()

    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "-uno") else "")


def _busy(strength: float, q1: float = 0.8) -> list[str]:
    return ["planted.rule=busy_draws", f"planted.q1={q1}", f"planted.q0={q1 / strength}"]


def _show(results: list[dict]) -> None:
    for r in results:
        print(json.dumps(r))


@app.local_entrypoint()
def smoke():
    over = ["inputs=all", "seed=0", *_busy(2.0), "train.epochs=1", "eval.n_boot=50"]
    jobs = [("gru", [*over, "run_name=smoke_busy_gru"], _commit(), True, SMOKE_OUT)]
    _show(batch.remote("smoke", "train", jobs))


@app.local_entrypoint()
def pilot():
    """Step 3: GRU `all` and `values`, seed 0; rule off and timing off only (no M2)."""
    commit = _commit()
    jobs = [
        ("gru", [f"inputs={inputs}", "seed=0", *_busy(s)], commit, False)
        for inputs in ("all", "values")
        for s in PILOT_STRENGTHS
    ]
    _show(batch.remote("pilot", "train", jobs))


@app.local_entrypoint()
def grid(strengths: str, models: str = "gru grud odernn"):
    """Step 4 and 5: every model x input x strength x seed, with the removal check."""
    commit = _commit()
    jobs = [
        (model, [f"inputs={inputs}", f"seed={seed}", *_busy(float(s))], commit, True)
        for model in models.split()
        for inputs in ("all", "values")
        for s in strengths.split()
        for seed in (0, 1, 2)
    ]
    print(f"{len(jobs)} runs")
    _show(batch.remote("grid", "train", jobs))


@app.local_entrypoint()
def specificity():
    """Step 2: the removal check on the 24 planted-HR GRU runs of E5 / D24."""
    commit = _commit()
    names = [
        f"physionet2012_gru_{inputs}_plantedHR-q0.8-s{s}_seed{seed}"
        for inputs in ("all", "values")
        for s in HR_STRENGTHS
        for seed in (0, 1, 2)
    ]
    _show(batch.remote("specificity", "evaluate", [(n, commit) for n in names]))


@app.local_entrypoint()
def measures(out: str = "results/removal_calibration"):
    folder = REPO / out
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in collect_and_measure.remote().items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")


@app.local_entrypoint()
def confirm_smoke():
    """Section 10 code path, one epoch, in the smoke folder."""
    commit = _commit()
    over = ["inputs=all", "seed=3", *_busy(1.25), "planted.seed=10"]
    over += ["train.epochs=1", "eval.n_boot=50", "run_name=smoke_confirm_gru"]
    _show(batch.remote("confirm_smoke", "shift", [("gru", over, commit, SMOKE_OUT)]))


@app.local_entrypoint()
def confirm():
    """Section 10: 3 models x all/values x seeds 3-5 x {s = 1, 1.1, 1.25 (planted), real}."""
    commit = _commit()
    jobs = [
        (model, [f"inputs={inputs}", f"seed={seed}", *planted], commit, CONFIRM_OUT)
        for model in ("gru", "grud", "odernn")
        for inputs in ("all", "values")
        for planted in ([*_busy(1.0), "planted.seed=10"], [*_busy(1.1), "planted.seed=10"],
                        [*_busy(1.25), "planted.seed=10"], [])
        for seed in (3, 4, 5)
    ]  # fmt: skip
    print(f"{len(jobs)} runs")
    _show(batch.remote("confirm", "shift", jobs))


@app.local_entrypoint()
def confirm_results(out: str = "results/removal_calibration"):
    folder = REPO / out
    for name, data in confirm_table.remote().items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")


def _cond(strength: float | None) -> list[str]:
    return [] if strength is None else [*_busy(strength), "planted.seed=10"]


@app.local_entrypoint()
def readout_smoke():
    """Plan 2026-12-07: one 1-epoch add-back GRU run with the channel arm, in the smoke folder."""
    over = ["inputs=all", "seed=3", *VIEWS["addback"], *_cond(1.25)]
    over += ["train.epochs=1", "eval.n_boot=50", "run_name=smoke_readout_gru"]
    _show(batch.remote("readout_smoke", "shift", [("gru", over, _commit(), SMOKE_OUT, True)]))


@app.local_entrypoint()
def readout():
    """Part A: 3 models x {snapshot values, add-back all} x seeds 3-5 x {s = 1, 1.1, 1.25, real}."""
    commit = _commit()
    jobs = [
        (model, [f"inputs={inputs}", f"seed={seed}", *VIEWS[view], *_cond(s)], commit,
         CONFIRM_OUT, view == "addback")
        for model in ("gru", "grud", "odernn")
        for inputs, view in (("values", "snapshot"), ("all", "addback"))
        for s in (1.0, 1.1, 1.25, None)
        for seed in (3, 4, 5)
    ]  # fmt: skip
    print(f"{len(jobs)} runs")
    _show(batch.remote("readout", "shift", jobs))


@app.local_entrypoint()
def channel_ff():
    """Part A: the channel arm on the 36 forward-fill `all` runs of section 10 (no training)."""
    commit = _commit()
    names = [
        f"physionet2012_{model}_all{'' if s is None else f'_plantedBusyDraws-q0.8-s{s:.3g}'}"
        f"_seed{seed}"
        for model in ("gru", "grud", "odernn")
        for s in (1.0, 1.1, 1.25, None)
        for seed in (3, 4, 5)
    ]
    jobs = [(n, CHANNEL_ARM, commit, CONFIRM_OUT) for n in names]
    _show(batch.remote("channel_ff", "more", jobs))


@app.local_entrypoint()
def hours_high():
    """Part B: whole busy hours, state vs random, p 0.35-0.50, on the 72 grid runs."""
    commit = _commit()
    args = ["--perturb", "random_hours", "state_hours", "--p", "0.35", "0.4", "0.45", "0.5"]
    names = [
        f"physionet2012_{model}_{inputs}_plantedBusyDraws-q0.8-s{s}_seed{seed}"
        for model in ("gru", "grud", "odernn")
        for inputs in ("all", "values")
        for s in GRID_STRENGTHS
        for seed in (0, 1, 2)
    ]
    _show(batch.remote("hours_high", "more", [(n, args, commit, OUT) for n in names]))


@app.local_entrypoint()
def readout_results(out: str = "results/removal_calibration"):
    folder = REPO / out
    for name, data in readout_table.remote().items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")


SEPSIS_VARIANTS = {  # variant -> (inputs, view overrides, channel arms of the thinning)
    "ff_all": ("all", [], ["pattern", "values"]),
    "ff_values": ("values", [], []),
    "snap_values": ("values", VIEWS["snapshot"], []),
    "addback_all": ("all", VIEWS["addback"], ["pattern"]),
}


@app.local_entrypoint()
def sepsis_smoke():
    """Part D code path: one 1-epoch add-back GRU sepsis run with the pattern arm, smoke folder."""
    over = ["inputs=all", "seed=0", *VIEWS["addback"], "train.epochs=1", "eval.n_boot=50"]
    over += ["run_name=smoke_sepsis_gru"]
    job = ("gru", over, _commit(), SMOKE_OUT, ["pattern"])
    _show(batch.remote("sepsis_smoke", "sepsis", [job]))


@app.local_entrypoint()
def sepsis():
    """Part D: 3 models x 4 variants x seeds 0-2, trained on hospital 1."""
    commit = _commit()
    jobs = [
        (model, [f"inputs={inputs}", f"seed={seed}", *view], commit, SEPSIS_OUT, arms)
        for model in ("gru", "grud", "odernn")
        for inputs, view, arms in SEPSIS_VARIANTS.values()
        for seed in (0, 1, 2)
    ]
    print(f"{len(jobs)} runs")
    _show(batch.remote("sepsis", "sepsis", jobs))


GROUP_THIN = ["--perturb", "thin_ratediff", "thin_comparable", "thin_vitals", "thin_labs",
              "--seed", "0", "1", "2", "--channel", "pattern"]  # fmt: skip
AUG_OVER = ["train.augment.p_max=0.3"]


@app.local_entrypoint()
def groups():
    """Plan 2026-12-15, step 2: group thinning (pattern channel) on part D's 9 forward-fill
    `all` runs."""
    commit = _commit()
    jobs = [(f"physionet2019_{model}_all_seed{seed}", GROUP_THIN, commit, SEPSIS_OUT)
            for model in ("gru", "grud", "odernn") for seed in (0, 1, 2)]  # fmt: skip
    print(f"{len(jobs)} evaluations")
    _show(batch.remote("groups", "more", jobs))


@app.local_entrypoint()
def groups_results(out: str = "results/removal_calibration"):
    folder = REPO / out
    for name, data in groups_table.remote().items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")


@app.local_entrypoint()
def aug_smoke():
    """E8 code path: one 1-epoch augmented GRU sepsis run with both channel arms, smoke folder."""
    over = ["inputs=all", "seed=0", *AUG_OVER, "train.epochs=1", "eval.n_boot=50",
            "run_name=smoke_sepsis_gru_aug"]  # fmt: skip
    job = ("gru", over, _commit(), SMOKE_OUT, ["pattern", "values"])
    _show(batch.remote("aug_smoke", "sepsis", [job]))


@app.local_entrypoint()
def aug():
    """Plan 2026-12-15, step 3 (E8): 3 models x forward fill `all`/`values` x seeds 0-2,
    trained with random removal, next to part D's runs."""
    commit = _commit()
    jobs = [
        (model, [f"inputs={inputs}", f"seed={seed}", *AUG_OVER], commit, SEPSIS_OUT, arms)
        for model in ("gru", "grud", "odernn")
        for inputs, _, arms in (SEPSIS_VARIANTS["ff_all"], SEPSIS_VARIANTS["ff_values"])
        for seed in (0, 1, 2)
    ]
    print(f"{len(jobs)} runs")
    _show(batch.remote("aug", "sepsis", jobs))


@app.local_entrypoint()
def aug_results(out: str = "results/removal_calibration"):
    folder = REPO / out
    for name, data in aug_table.remote().items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")


EXT_MODELS = "transformer tcn"
GRID = [(h, lr, wd) for h in (64, 128) for lr in ("1.0e-3", "3.0e-4") for wd in ("0.0", "1.0e-5")]


@app.local_entrypoint()
def ext_tune(models: str = EXT_MODELS):
    """Step 4.1: the D20 grid for each model and task, seed 0, `all`, no test scoring."""
    commit = _commit()
    jobs = [
        (f"configs/experiment/{task}_{model}.yaml",
         ["inputs=all", "seed=0", f"model.hidden_size={h}", f"train.lr={lr}",
          f"train.weight_decay={wd}", "eval.test=false",
          f"run_name=tune_{task}_{model}_all_h{h}_lr{lr}_wd{wd}"], commit, OUT)
        for model in models.split() for task in ("mortality", "sepsis") for h, lr, wd in GRID
    ]  # fmt: skip
    print(f"{len(jobs)} tuning runs")
    _show(batch.remote("ext_tune", "only", jobs))


@app.local_entrypoint()
def ext_pick(models: str = EXT_MODELS):
    """Step 4.2: pick_config --write in the volume; the tuned configs are written locally."""
    for name, data in pick_table.remote(models.split()).items():
        path = REPO / "configs" / "experiment" / name
        path.write_bytes(data)
        print(f"-> {path}")


@app.local_entrypoint()
def ext_train(models: str = EXT_MODELS):
    """Step 4.3-4.4: D31 with the tuned configs, standard evaluation and D27."""
    commit = _commit()
    jobs = []
    for model in models.split():
        for task in ("mortality", "sepsis"):
            jobs += [
                (
                    f"configs/experiment/{task}_{model}.yaml",
                    [f"inputs={i}", f"seed={k}"],
                    commit,
                    OUT,
                )
                for i in ("values", "pattern", "all")
                for k in (0, 1, 2)
            ]
        jobs += [
            (
                f"configs/experiment/sepsis_comparable_{model}.yaml",
                [f"inputs={i}", f"seed={k}"],
                commit,
                OUT,
            )
            for i in ("values", "all")
            for k in (0, 1, 2)
        ]
        jobs += [
            (
                f"configs/experiment/mortality_{model}.yaml",
                [
                    f"inputs={i}",
                    f"seed={k}",
                    "planted.variable=HR",
                    "planted.q1=0.8",
                    f"planted.q0={0.8 / float(s)}",
                ],
                commit,
                OUT,
            )
            for i in ("all", "values")
            for s in HR_STRENGTHS
            for k in (0, 1, 2)
        ]
    print(f"{len(jobs)} runs")  # fmt: skip
    _show(batch.remote("ext_train", "std", jobs))


@app.local_entrypoint()
def ext_readout(models: str = EXT_MODELS):
    """E7: section 10 / part A mortality runs (seeds 3-5) and part D sepsis runs (seeds 0-2)."""
    commit = _commit()
    mortality = [
        (model, [f"inputs={inputs}", f"seed={seed}", *view, *_cond(s)], commit, CONFIRM_OUT,
         inputs == "all")
        for model in models.split()
        for inputs, view in (("all", []), ("values", []), ("values", VIEWS["snapshot"]),
                             ("all", VIEWS["addback"]))
        for s in (1.0, 1.1, 1.25, None)
        for seed in (3, 4, 5)
    ]  # fmt: skip
    sepsis = [
        (model, [f"inputs={inputs}", f"seed={seed}", *view], commit, SEPSIS_OUT, arms)
        for model in models.split()
        for inputs, view, arms in SEPSIS_VARIANTS.values()
        for seed in (0, 1, 2)
    ]
    print(f"{len(mortality)} mortality and {len(sepsis)} sepsis runs")
    handles = [batch.spawn("ext_mortality", "shift", mortality),
               batch.spawn("ext_sepsis", "sepsis", sepsis)]  # fmt: skip
    for h in handles:
        _show(h.get())


@app.local_entrypoint()
def ext_results(
    models: str = EXT_MODELS,
    out: str = "results/extension_models",
    d31: bool = True,
    e1: bool = True,
):
    folder = REPO / out
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in ext_table.remote(models.split(), d31, e1).items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")


@app.local_entrypoint()
def ext_d31(models: str = EXT_MODELS, out: str = "results/extension_models"):
    """D31 tables in parallel parts; run with --detach. If the client is lost, fetch the parts
    with `modal volume get missingness-runs tables/extension_models`."""
    folder = REPO / out
    folder.mkdir(parents=True, exist_ok=True)
    handles = [ext_d31_part.spawn(part) for part in ("runs", *models.split())]
    for h in handles:
        for name, data in h.get().items():
            (folder / name).write_bytes(data)
            print(f"-> {folder / name}")
    _merge_measures(folder, models.split())


def _merge_measures(folder: Path, models: list[str]) -> None:
    """measures_<model>.csv -> measures.csv (stdlib csv: the local client may lack pandas)."""
    import csv

    parts = [folder / f"measures_{m}.csv" for m in models]
    rows, fields = [], []
    for part in parts:
        with part.open(newline="") as f:
            reader = csv.DictReader(f)
            fields += [c for c in reader.fieldnames or [] if c not in fields]
            rows += list(reader)
    with (folder / "measures.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for part in parts:
        part.unlink()
    print(f"-> {folder / 'measures.csv'} ({len(rows)} rows)")


RULER_STRENGTHS = (1.0, 1.1, 1.25, 1.5)


def _labs() -> list[str]:
    """The 26 labs of the sepsis data config (plain text parse: the local modal client may lack
    PyYAML)."""
    names, inside = [], False
    for line in (REPO / "configs" / "data" / "physionet2019.yaml").read_text().splitlines():
        if line.startswith("variables:"):
            inside = True
        elif inside and line.strip().startswith("- "):
            names.append(line.strip()[2:].split("#")[0].strip())
        elif inside and line.strip() and not line.strip().startswith("#"):
            break
    labs = names[8:]  # the 8 vital signs come first
    assert len(labs) == 26 and "HR" not in labs
    return labs


@app.local_entrypoint()
def ruler(smoke: bool = False):
    """Step 5: planted whole lab draws, 3 models x `all`/`values` x 4 strengths x seeds 0-2."""
    commit, labs = _commit(), "[" + ", ".join(_labs()) + "]"
    rule_off = [["--perturb", "planted_off", "--seed", "0"]]

    def plant(s: float) -> list[str]:
        return [f"planted.variable={labs}", "planted.name=labs", "planted.q1=0.8",
                f"planted.q0={0.8 / s}"]  # fmt: skip

    if smoke:
        over = ["inputs=all", "seed=0", *plant(1.25), "train.epochs=1", "eval.n_boot=50",
                "run_name=smoke_sepsis_ruler"]  # fmt: skip
        _show(batch.remote("ruler_smoke", "sepsis",
                           [("gru", over, commit, SMOKE_OUT, ["pattern"], rule_off)]))  # fmt: skip
        return
    jobs = [
        (model, [f"inputs={inputs}", f"seed={seed}", *plant(s)], commit, SEPSIS_OUT,
         ["pattern"] if inputs == "all" else [], rule_off)
        for model in ("gru", "grud", "odernn")
        for inputs in ("all", "values")
        for s in RULER_STRENGTHS
        for seed in (0, 1, 2)
    ]  # fmt: skip
    print(f"{len(jobs)} runs")
    _show(batch.remote("ruler", "sepsis", jobs))


@app.local_entrypoint()
def ruler_results(out: str = "results/removal_calibration"):
    folder = REPO / out
    for name, data in ruler_table.remote().items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")


@app.local_entrypoint()
def sepsis_results(out: str = "results/removal_calibration"):
    folder = REPO / out
    for name, data in sepsis_table.remote().items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")


# ---- plan 2026-12-17: E9 (checks without training) and E10 (invariance training) ----------

ALL_MODELS = "gru grud odernn transformer tcn"
PART_D = ("all", "values", "values_snapshot", "all_snapshot-addback")  # run-name parts
CONS_WEIGHTS = ("1", "10", "100")
CONS_P_MAX = "0.3"  # the same random removal as E8 (train.augment.p_max)
DROP = ["--perturb", "drop_unseen"]


def _have(folder: str) -> set[str]:
    """Run folders in this workspace's volume under ``folder``."""
    return {Path(e.path).name for e in volume.listdir(folder)}


@app.local_entrypoint()
def e9(models: str = ALL_MODELS):
    """E9: mask and gaps channels of the thinning (forward-fill `all`), and drop_unseen on
    every part-D and D31 sepsis run, for the runs this workspace holds."""
    commit, sep, std = _commit(), _have("sepsis"), _have("outputs")
    jobs = []
    for m in models.split():
        for k in (0, 1, 2):
            name = f"physionet2019_{m}_all_seed{k}"
            if name in sep:
                for ch in ("mask", "gaps"):
                    args = ["--perturb", "thin", "--seed", "0", "1", "2", "--channel", ch]
                    jobs.append((name, args, commit, SEPSIS_OUT))
            jobs += [(f"physionet2019_{m}_{p}_seed{k}", DROP, commit, SEPSIS_OUT)
                     for p in PART_D if f"physionet2019_{m}_{p}_seed{k}" in sep]  # fmt: skip
            jobs += [(f"physionet2019_{m}_{p}_seed{k}", DROP, commit, OUT)
                     for p in ("all", "values", "pattern")
                     if f"physionet2019_{m}_{p}_seed{k}" in std]  # fmt: skip
    print(f"{len(jobs)} evaluations")
    _show(batch.remote("e9", "more", jobs))


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=8, memory=16384, timeout=3600)
def e9_table(models: list[str]) -> dict[str, bytes]:
    """E9: scripts/risk_checks.py on this workspace's runs."""
    import sys
    import tempfile

    volume.reload()
    tmp = Path(tempfile.mkdtemp())
    _run([sys.executable, "scripts/risk_checks.py", "--outputs", SEPSIS_OUT, "--std-outputs",
          OUT, "--models", *models, "--out", str(tmp)], _env(SEPSIS_OUT, ""))  # fmt: skip
    return {f.name: f.read_bytes() for f in tmp.iterdir()}


@app.local_entrypoint()
def e9_results(part: str, models: str, out: str = "results/risk_checks"):
    """E9 tables of one workspace -> <out>/parts/<part>/; then
    ``python scripts/risk_checks.py --merge <out>``."""
    folder = REPO / out / "parts" / part
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in e9_table.remote(models.split()).items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")


def _cons(weight: str) -> list[str]:
    return [f"train.consistency.weight={weight}", f"train.consistency.p_max={CONS_P_MAX}"]


@app.local_entrypoint()
def e10_smoke(model: str = "gru"):
    """E10 code path: one 1-epoch invariance run with the pattern channel and drop_unseen."""
    over = ["inputs=all", "seed=0", *_cons("1"), "train.epochs=1", "eval.n_boot=50",
            f"run_name=smoke_sepsis_{model}_cons"]  # fmt: skip
    job = (model, over, _commit(), SMOKE_OUT, ["pattern"], (DROP,))
    _show(batch.remote("e10_smoke", "sepsis", [job]))


@app.local_entrypoint()
def e10(models: str = "gru grud odernn"):
    """E10: forward-fill `all` x 3 penalty weights x seeds 0-2, trained at hospital 1 with the
    invariance loss; thinning, its pattern channel and drop_unseen, next to part D's runs."""
    commit = _commit()
    jobs = [
        (m, ["inputs=all", f"seed={k}", *_cons(w)], commit, SEPSIS_OUT, ["pattern"], (DROP,))
        for m in models.split()
        for w in CONS_WEIGHTS
        for k in (0, 1, 2)
    ]
    print(f"{len(jobs)} runs")
    _show(batch.remote("e10_" + "_".join(models.split()), "sepsis", jobs))


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=8, memory=16384, timeout=3600)
def e10_table(models: list[str]) -> dict[str, bytes]:
    """E10: scripts/invariance_training.py on this workspace's runs."""
    import sys
    import tempfile

    volume.reload()
    tmp = Path(tempfile.mkdtemp())
    _run([sys.executable, "scripts/invariance_training.py", "--outputs", SEPSIS_OUT,
          "--models", *models, "--out", str(tmp)], _env(SEPSIS_OUT, ""))  # fmt: skip
    return {f.name: f.read_bytes() for f in tmp.iterdir()}


@app.local_entrypoint()
def e10_results(part: str, models: str, out: str = "results/invariance_training"):
    """E10 table of one workspace -> <out>/parts/<part>/; then
    ``python scripts/invariance_training.py --merge <out>``."""
    folder = REPO / out / "parts" / part
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in e10_table.remote(models.split()).items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")
