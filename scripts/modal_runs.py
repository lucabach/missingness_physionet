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
    modal run scripts/modal_runs.py::aug_smoke           # step 3 (E2): one 1-epoch augmented run
    modal run --detach scripts/modal_runs.py::aug        # step 3 (E2): 18 augmented sepsis runs
    modal run scripts/modal_runs.py::aug_results         # step 3 -> results/removal_calibration/
    MODAL_PROFILE=<profile> modal run ...                # choose the workspace per command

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
def train_sepsis(model: str, overrides: list[str], commit: str, out_dir: str, arms: list) -> dict:
    """Part D: train one sepsis run on hospital 1 (skipped if done), thinning seeds 0-2, and the
    channel ``arms`` ('pattern', 'values') of the thinning."""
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
    volume.commit()
    metrics = json.loads((Path(out_dir) / name / "metrics.json").read_text())
    return {"run": name, "val_auroc": metrics["val_auroc"], "epochs": metrics["epochs"]}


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


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=0.25, memory=512, timeout=6 * 3600)
def batch(label: str, kind: str, jobs: list) -> list[dict]:
    """Run ``jobs`` in parallel containers and write a summary to /runs/batches/<label>.json."""
    workers = {
        "train": train_and_evaluate,
        "evaluate": evaluate_existing,
        "shift": train_and_shift,
        "more": evaluate_more,
        "sepsis": train_sepsis,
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
    """E2 code path: one 1-epoch augmented GRU sepsis run with both channel arms, smoke folder."""
    over = ["inputs=all", "seed=0", *AUG_OVER, "train.epochs=1", "eval.n_boot=50",
            "run_name=smoke_sepsis_gru_aug"]  # fmt: skip
    job = ("gru", over, _commit(), SMOKE_OUT, ["pattern", "values"])
    _show(batch.remote("aug_smoke", "sepsis", [job]))


@app.local_entrypoint()
def aug():
    """Plan 2026-12-15, step 3 (E2): 3 models x forward fill `all`/`values` x seeds 0-2,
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


@app.local_entrypoint()
def sepsis_results(out: str = "results/removal_calibration"):
    folder = REPO / out
    for name, data in sepsis_table.remote().items():
        (folder / name).write_bytes(data)
        print(f"-> {folder / name}")
