"""Compare recorded and thinned sepsis test masks; write only aggregate diagnostics.

Run from the repository root:
    python scripts/observation_shift/distribution_diagnostics.py

This reproduces D14, which uses test rates descriptively. Do not use these rates to fit a
training-time policy. Dataset: PhysioNet/CinC 2019 (Reyna et al., 2020; Goldberger et al., 2000).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from missingness.config import load_config
from missingness.data.records import PatientRecord, records_from_frame
from missingness.data.splits import load_splits
from missingness.paths import CONFIG_DIR, PROCESSED_DIR, REPO_ROOT
from missingness.perturb import check_only_removed, measurement_rates, thin_to_rates

SEEDS = (0, 1, 2)
PAIRS = (("Hgb", "Hct"), ("Chloride", "Potassium"), ("SBP", "DBP"))
COHORTS = ("hospital1_recorded", "hospital1_thinned", "hospital2_recorded")
LABELS = ("Recorded hospital 1", "Thinned hospital 1", "Recorded hospital 2")
COLORS = ("#2860a2", "#bf591c", "#1c7964")
MARKERS = ("o", "D", "x")


def load_test_records(cfg: dict) -> dict[str, list[PatientRecord]]:
    """Read just the rows used by the standard loader's two sepsis test sets."""
    data = cfg["data"]
    test_ids = load_splits(data["name"], cfg["split_seed"])["test"]
    frame = pd.read_parquet(
        PROCESSED_DIR / data["name"] / "timeseries.parquet",
        filters=[("patient_id", "in", test_ids), ("hour", "<=", data["max_hour"])],
    )
    return {
        site: records_from_frame(
            frame[frame["source"] == site], data["variables"], data["static"], stay_label=False
        )
        for site in data["test_sources"]
    }


def patient_counts(records: list[PatientRecord], variables: list[str]) -> np.ndarray:
    """Pack additive counts with shape (patients, 2, statistics).

    Axis 1 holds the numerator at index 0 and its denominator at index 1.
    With D variables, axis 2 is laid out as follows:

    - [0, D): variable observation rates, in the configured variable order.
    - [D, 2D + 1): frequencies of exactly 0 through D observations in an hour.
    - 2D + 1: mean number of observations per hour.
    - From 2D + 2: for each (a, b) in PAIRS, P(a and b), P(b | a), P(a | b).
    """
    pair_indices = [(variables.index(a), variables.index(b)) for a, b in PAIRS]
    n_variables = len(variables)
    counts_by_patient = []

    for record in records:
        mask = ~np.isnan(record.values)
        observations_per_hour = mask.sum(axis=1)

        # All three blocks divide by patient-hours, including hours with zero observations.
        numerator = [
            *mask.sum(axis=0),
            *np.bincount(observations_per_hour, minlength=n_variables + 1),
            observations_per_hour.sum(),
        ]
        denominator = [len(mask)] * len(numerator)

        # Each pair shares the same joint count. The conditional denominators count
        # only hours in which the conditioning variable was observed.
        for a_index, b_index in pair_indices:
            hours_with_both = (mask[:, a_index] & mask[:, b_index]).sum()
            numerator.extend((hours_with_both, hours_with_both, hours_with_both))
            denominator.extend((len(mask), mask[:, a_index].sum(), mask[:, b_index].sum()))

        counts_by_patient.append((numerator, denominator))
    return np.asarray(counts_by_patient)


def sample_weights(n_patients: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap whole patients, representing draws as multiplicities."""
    return rng.multinomial(n_patients, np.full(n_patients, 1 / n_patients), size=n_boot)


def summarize(samples: list[np.ndarray], weights: np.ndarray) -> pd.DataFrame:
    """Separate fixed-cohort seed variation from conditional patient-bootstrap intervals."""
    # Each row counts how many times each whole patient was drawn. The first row
    # includes every patient once, giving the point estimate on the original cohort.
    patient_multiplicities = np.vstack((np.ones(weights.shape[1]), weights))

    # Pool numerators and denominators before dividing; averaging patient-level ratios
    # would weight short and long records equally instead of weighting patient-hours.
    ratios_by_seed = []
    for sample in samples:
        numerator = patient_multiplicities @ sample[:, 0, :]
        denominator = patient_multiplicities @ sample[:, 1, :]
        ratio = np.full(numerator.shape, np.nan)
        np.divide(numerator, denominator, out=ratio, where=denominator > 0)
        ratios_by_seed.append(ratio)

    # Axes are seed, patient draw, statistic. Average seeds within each patient draw;
    # the interval then varies patient composition with the fitted policy and masks fixed.
    ratios = np.asarray(ratios_by_seed)
    fixed_cohort_estimates = ratios[:, 0, :]
    seed_averaged_draws = ratios.mean(axis=0)
    low, high = np.quantile(seed_averaged_draws[1:], [0.025, 0.975], axis=0)
    table = pd.DataFrame(
        {"estimate": seed_averaged_draws[0], "patient_ci_low": low, "patient_ci_high": high}
    )

    # Report seed variation on the fixed cohort separately from the bootstrap interval.
    if len(samples) > 1:
        for seed, point in zip(SEEDS, fixed_cohort_estimates, strict=True):
            table[f"thinning_seed_{seed}"] = point
        table["seed_min"] = fixed_cohort_estimates.min(axis=0)
        table["seed_max"] = fixed_cohort_estimates.max(axis=0)
    return table


def plot_rates(table: pd.DataFrame, output: Path) -> None:
    """Show the diagonal plus a named comparison for all 34 variables."""
    # Compare both hospital-1 versions against the same hospital-2 reference.
    cohorts = [table[table["cohort"] == cohort] for cohort in COHORTS]
    target = cohorts[2]["estimate"].to_numpy()
    fig, (match, profile) = plt.subplots(1, 2, figsize=(12, 9), layout="constrained")
    match.plot([0, 1], [0, 1], "--", color="0.5", lw=1, label="Perfect match")
    for rates, label, color, marker in zip(
        cohorts[:2], LABELS[:2], COLORS[:2], MARKERS[:2], strict=True
    ):
        match.scatter(target, rates["estimate"], label=label, color=color, marker=marker, s=26)
    match.set(xlabel="Recorded hospital 2 rate", ylabel="Hospital 1 rate", title="Target agreement")
    match.set_yscale("symlog", linthresh=0.01)
    match.set_xlim(-0.0004, 1)
    match.set_ylim(-0.0004, 1)
    match.set_box_aspect(1)
    match.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    match.legend(loc="upper left", fontsize=8)

    # The second panel names every variable, including those that overlap on the diagonal.
    y = np.arange(len(target))
    for rates, label, color, marker, offset in zip(
        cohorts, LABELS, COLORS, MARKERS, (-0.22, 0, 0.22), strict=True
    ):
        profile.scatter(
            rates["estimate"], y + offset, label=label, color=color, marker=marker, s=15
        )
    profile.set(
        yticks=y,
        yticklabels=cohorts[2]["variable"],
        xlabel="Observation rate",
        title="All 34 variables",
    )
    profile.invert_yaxis()
    profile.tick_params(axis="y", labelsize=8)
    profile.legend(loc="upper center", bbox_to_anchor=(0.5, -0.065), ncols=2, fontsize=8)
    for ax in (match, profile):
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlim(-0.0004, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
    fig.suptitle("Observation rates on the sepsis test split (through ICU hour 59)")
    fig.supxlabel(
        "Thinned estimates average seeds 0–2. See CSV for seed ranges and patient CIs.", fontsize=9
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_counts(table: pd.DataFrame, output: Path) -> None:
    """Plot the observation-count PMF and its pointwise patient-bootstrap intervals."""
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for cohort, label, color in zip(COHORTS, LABELS, COLORS, strict=True):
        rows = table[table["cohort"] == cohort]
        x = rows["observation_count"].to_numpy()
        y = rows["estimate"].to_numpy()
        ax.plot(x, y, marker=".", lw=1.6, label=label, color=color)
        ax.fill_between(x, rows["patient_ci_low"], rows["patient_ci_high"], color=color, alpha=0.16)
        if cohort == COHORTS[1]:
            ax.vlines(
                x,
                rows["seed_min"],
                rows["seed_max"],
                color=color,
                lw=2.8,
                label="Thinning seed min–max",
                zorder=4,
            )
    ax.set(
        xlabel="Observed variables in a patient-hour",
        ylabel="Share of patient-hours",
        xlim=(0, int(table["observation_count"].max())),
        ylim=(0, None),
        title="Observations per patient-hour",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend()
    fig.supxlabel(
        "Shaded: pointwise 95% patient-bootstrap intervals. Lines: cohort estimates.", fontsize=9
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    # Refuse existing output directories before loading any data.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "observation_shift" / "distribution_diagnostics",
    )
    args = parser.parse_args()
    out = args.output_dir
    if out.exists():
        parser.error("choose a new output directory; existing files are not overwritten")
    matplotlib.use("Agg")

    # Use the committed test split and hour cutoff to reproduce the descriptive D14 comparison.
    cfg = load_config(CONFIG_DIR / "experiment" / "sepsis_gru.yaml")
    variables = cfg["data"]["variables"]
    n_variables = len(variables)
    sets = load_test_records(cfg)
    source_test, target_test = sets["hospital1"], sets["hospital2"]
    target_rates = measurement_rates(target_test)

    # Keep one count array per thinning seed in the same patient order as recorded hospital 1.
    source_counts = patient_counts(source_test, variables)
    thinned_counts_by_seed = []
    for seed in SEEDS:
        thinned = thin_to_rates(source_test, target_rates, seed=seed)
        check_only_removed(source_test, thinned)
        thinned_counts_by_seed.append(patient_counts(thinned, variables))

    # Recorded and thinned hospital 1 use the same weights because the patients are paired.
    # Hospital 2 is a separate cohort and gets an independent set of bootstrap draws.
    rng = np.random.default_rng(20261213)
    source_weights = sample_weights(len(source_test), 1000, rng)
    target_weights = sample_weights(len(target_test), 1000, rng)
    summaries = (
        summarize([source_counts], source_weights),
        summarize(thinned_counts_by_seed, source_weights),
        summarize([patient_counts(target_test, variables)], target_weights),
    )

    # Unpack the statistic axis documented in patient_counts: D rates, D+1 count
    # frequencies, one mean, then three probabilities per pair.
    table = pd.concat(dict(zip(COHORTS, summaries, strict=True)), names=["cohort"]).reset_index(
        level=0
    )
    mean_count_index = 2 * n_variables + 1
    pair_start_index = mean_count_index + 1
    rates = table[table.index < n_variables].assign(
        variable=lambda t: np.asarray(variables)[t.index]
    )
    counts = table[table.index.to_series().between(n_variables, mean_count_index - 1)].assign(
        observation_count=lambda t: t.index - n_variables
    )
    mean_count = table.loc[[mean_count_index]]
    pair_stats = [
        stat for a, b in PAIRS for stat in (f"P({a} and {b})", f"P({b}|{a})", f"P({a}|{b})")
    ]
    pairs = table[table.index >= pair_start_index].assign(
        statistic=lambda t: np.asarray(pair_stats)[t.index - pair_start_index]
    )

    # Write aggregate tables and figures only; patient-level counts stay in memory.
    out.mkdir(parents=True)
    for name, data, key in (
        ("observation_rates", rates, "variable"),
        ("observation_counts", counts, "observation_count"),
        ("co_observation", pairs, "statistic"),
        ("mean_observations_per_hour", mean_count, None),
    ):
        columns = ["cohort", key] if key else ["cohort"]
        data[[*columns, *data.columns.drop(columns)]].to_csv(out / f"{name}.csv", index=False)
    plot_rates(rates, out / "observation_rates.png")
    plot_counts(counts, out / "observation_counts.png")
    print(
        f"Distribution diagnostics: {len(source_test)} hospital-1 and "
        f"{len(target_test)} hospital-2 test patients -> {out}"
    )


if __name__ == "__main__":
    main()
