import numpy as np
import pytest

from missingness.perturb import (
    check_only_removed,
    measurement_rates,
    paired_removal,
    thin_to_rates,
)


def test_paired_removal_keeps_patients_and_matches_counts(records):
    rand, state, achieved = paired_removal(records, p=0.3, seed=0)
    check_only_removed(records, rand)
    check_only_removed(records, state)
    assert 0 < achieved <= 0.3 + 1e-9
    for o, r, s in zip(records, rand, state, strict=True):
        assert o.n_observed - r.n_observed == o.n_observed - s.n_observed


def test_thinning_matches_target_rates_and_only_removes(records):
    h1 = [r for r in records if r.source == "hospital1"]  # measures more (synthetic)
    h2 = [r for r in records if r.source == "hospital2"]
    target = measurement_rates(h2)
    thinned = thin_to_rates(h1, target, seed=0)
    check_only_removed(h1, thinned)
    assert [r.patient_id for r in thinned] == [r.patient_id for r in h1]
    np.testing.assert_allclose(measurement_rates(thinned), target, atol=0.08)


def test_invariant_check_catches_added_values(records):
    bad = [r.with_values(np.nan_to_num(r.values)) for r in records]  # fills NaNs
    with pytest.raises(AssertionError, match="new observations"):
        check_only_removed(records, bad)


def test_matched_random_removal_takes_same_count_per_variable(records):
    rand, state, _ = paired_removal(records, p=0.1, seed=1, match_variables=True)
    check_only_removed(records, rand)
    for o, r, s in zip(records, rand, state, strict=True):
        obs = ~np.isnan(o.values)
        removed_r = (obs & np.isnan(r.values)).sum(axis=0)
        removed_s = (obs & np.isnan(s.values)).sum(axis=0)
        np.testing.assert_array_equal(removed_r, removed_s)


def test_unmatched_random_removal_still_matches_total(records):
    rand, state, _ = paired_removal(records, p=0.1, seed=1, match_variables=False)
    check_only_removed(records, rand)
    for r, s in zip(rand, state, strict=True):
        assert r.n_observed == s.n_observed


def test_planted_rule_only_removes_and_links_mask_to_outcome(records):
    from missingness.perturb import planted_keep_rate, planted_off, planted_removal

    on = planted_removal(records, variable=0, q1=1.0, q0=0.25, seed=0)
    off = planted_off(records, variable=0, q1=1.0, q0=0.25, seed=0)
    check_only_removed(records, on)
    check_only_removed(records, off)

    def kept(recs, pos):
        o = [r for r, r0 in zip(recs, records, strict=True) if r0.stay_label == pos]
        base = [r for r in records if r.stay_label == pos]
        return sum((~np.isnan(r.values[:, 0])).sum() for r in o) / max(
            sum((~np.isnan(r.values[:, 0])).sum() for r in base), 1
        )

    assert kept(on, 1) == 1.0 and kept(on, 0) < 0.4  # rule on: outcome decides
    rate = planted_keep_rate(records, 0, 1.0, 0.25)
    assert abs(kept(off, 1) - rate) < 0.15 and abs(kept(off, 0) - rate) < 0.15  # rule off
    same = planted_removal(records, variable=0, q1=0.5, q0=0.5, seed=0)
    assert abs(kept(same, 1) - kept(same, 0)) < 0.15  # control: no link
    for r, r0 in zip(on, records, strict=True):  # other variables untouched
        np.testing.assert_array_equal(np.isnan(r.values[:, 1:]), np.isnan(r0.values[:, 1:]))


def test_planted_whole_draws_remove_every_listed_variable_of_an_hour_together(records):
    from missingness.perturb import planted_keep_rate, planted_off, planted_removal

    draw = [0, 1]
    on = planted_removal(records, variable=draw, q1=1.0, q0=0.3, seed=0)
    off = planted_off(records, variable=draw, q1=1.0, q0=0.3, seed=0)
    check_only_removed(records, on)
    check_only_removed(records, off)
    for r, r0 in zip(on, records, strict=True):
        gone = ~np.isnan(r0.values[:, draw]).all(axis=1) & np.isnan(r.values[:, draw]).all(axis=1)
        changed = (np.isnan(r.values[:, draw]) != np.isnan(r0.values[:, draw])).any(axis=1)
        np.testing.assert_array_equal(changed, gone)  # a draw goes whole or not at all
        np.testing.assert_array_equal(np.isnan(r.values[:, 2:]), np.isnan(r0.values[:, 2:]))
        if r0.stay_label == 1:
            np.testing.assert_array_equal(np.isnan(r.values), np.isnan(r0.values))
    assert 0.3 < planted_keep_rate(records, draw, 1.0, 0.3) < 1.0


def test_whole_busy_hours_empty_busy_hours_and_reach_more(records):
    from missingness.perturb.removal import busy_hour_candidates

    p = 0.3
    rand, state, achieved = paired_removal(records, p=p, seed=0, whole_hours=True)
    _, _, achieved_extras = paired_removal(records, p=p, seed=0)
    check_only_removed(records, rand)
    check_only_removed(records, state)
    assert achieved >= achieved_extras  # whole hours give more candidates than the extras
    rng = np.random.default_rng(0)
    for o, r, s in zip(records, rand, state, strict=True):
        obs = ~np.isnan(o.values)
        counts = obs.sum(axis=1)
        busy = counts > int(np.floor(np.median(counts)))
        gone = obs & np.isnan(s.values)
        assert not gone[~busy].any()  # only busy hours lose values
        touched = gone.any(axis=1)
        partial = touched & (gone.sum(axis=1) < counts)
        assert partial.sum() <= 1  # whole hours, except at most the last one taken
        removed_r = (obs & np.isnan(r.values)).sum(axis=0)
        np.testing.assert_array_equal(removed_r, gone.sum(axis=0))  # matched per variable
        assert len(busy_hour_candidates(o, rng)) == obs[busy].sum()


def _busy(values):
    obs = ~np.isnan(values)
    counts = obs.sum(axis=1)
    return obs, counts, int(np.floor(np.median(counts)))


def test_planted_busy_extras_only_remove_extras_and_link_them_to_outcome(records):
    from missingness.perturb import planted_busy_off, planted_busy_removal
    from missingness.perturb.planted import busy_unit_count, planted_busy_keep_rate

    on = planted_busy_removal(records, q1=1.0, q0=0.25, unit="extras", seed=0)
    off = planted_busy_off(records, q1=1.0, q0=0.25, unit="extras", seed=0)
    check_only_removed(records, on)
    check_only_removed(records, off)
    for o, r in zip(records, on, strict=True):
        obs, counts, baseline = _busy(o.values)
        per_hour = (obs & np.isnan(r.values)).sum(axis=1)
        assert (per_hour[counts <= baseline] == 0).all()  # only busy hours lose values
        assert (per_hour <= np.maximum(counts - baseline, 0)).all()  # never below the median
        if o.stay_label:
            assert per_hour.sum() == 0  # q1 = 1: patients with the outcome keep every extra

    def kept(recs, pos):
        pairs = [(r, r0) for r, r0 in zip(recs, records, strict=True) if r0.stay_label == pos]
        gone = sum((~np.isnan(r0.values) & np.isnan(r.values)).sum() for r, r0 in pairs)
        return 1 - gone / max(sum(busy_unit_count(r0, "extras") for _, r0 in pairs), 1)

    assert kept(on, 0) < 0.4  # rule on: the others keep about a quarter of their extras
    rate = planted_busy_keep_rate(records, 1.0, 0.25, "extras")
    assert abs(kept(off, 1) - rate) < 0.15 and abs(kept(off, 0) - rate) < 0.15  # rule off


def test_planted_busy_hours_remove_whole_busy_hours(records):
    from missingness.perturb import planted_busy_removal

    on = planted_busy_removal(records, q1=1.0, q0=0.25, unit="hours", seed=0)
    check_only_removed(records, on)
    for o, r in zip(records, on, strict=True):
        obs, counts, baseline = _busy(o.values)
        per_hour = (obs & np.isnan(r.values)).sum(axis=1)
        assert ((per_hour == 0) | (per_hour == counts)).all()  # an hour goes whole or not at all
        assert (per_hour[counts <= baseline] == 0).all()


def test_planted_busy_draws_keep_routine_variables_and_drop_the_rest_together(records):
    from missingness.perturb import planted_busy_removal

    on = planted_busy_removal(records, q1=1.0, q0=0.25, unit="draws", seed=0)
    check_only_removed(records, on)
    n_gone = 0
    for o, r in zip(records, on, strict=True):
        obs, counts, baseline = _busy(o.values)
        routine = obs[counts > 0].mean(axis=0) > 0.5
        gone = obs & np.isnan(r.values)
        assert not gone[:, routine].any()  # routine variables stay
        assert not gone[counts <= baseline].any()  # only busy hours
        for t in np.flatnonzero(gone.any(axis=1)):  # the rest of the hour goes together
            np.testing.assert_array_equal(gone[t], obs[t] & ~routine)
        if o.stay_label:
            assert not gone.any()
        n_gone += gone.sum()
    assert n_gone > 0


def test_timing_off_keeps_the_counts_and_moves_the_deletions(records):
    from missingness.perturb import planted_busy_removal, planted_timing_off

    on = planted_busy_removal(records, q1=1.0, q0=0.25, unit="extras", seed=0)
    moved = planted_timing_off(records, on, seed=0)
    check_only_removed(records, moved)
    outside = 0
    for o, r, m in zip(records, on, moved, strict=True):
        obs, counts, baseline = _busy(o.values)
        gone_on, gone_moved = obs & np.isnan(r.values), obs & np.isnan(m.values)
        np.testing.assert_array_equal(gone_on.sum(axis=0), gone_moved.sum(axis=0))
        outside += gone_moved[counts <= baseline].sum()
    assert outside > 0  # deletions now also fall outside the busy hours


def test_planted_rule_names_are_checked():
    from missingness.perturb.planted import planted_rule

    assert planted_rule({"variable": "HR", "q1": 0.8, "q0": 0.8}) == "variable"
    assert planted_rule({"rule": "busy_extras", "q1": 0.8, "q0": 0.4}) == "busy_extras"
    with pytest.raises(ValueError, match="unknown planted rule"):
        planted_rule({"rule": "busy", "q1": 0.8, "q0": 0.4})
