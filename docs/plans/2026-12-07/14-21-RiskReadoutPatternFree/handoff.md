# Handoff: parts B and C of the risk-readout plan (7 Dec 2026)

For an agent with no memory of the session that started this. Read `plan.md` (rules) and
`status.md` first. Repo: team repo `missingness_physionet`, branch `matteo/removal-calibration`
(push it after every commit; never push `main`). Commits without AI trailers (team rule).

## Done and verified

- Part A (72 runs + channel arm): finished, rules applied, results in
  `results/removal_calibration/README.md` (7 Dec section) and `readout_*.csv/json`. Committed.
- Part B evaluations (whole busy hours 35–50% on the 72 grid runs in `/runs/outputs`): finished,
  72 of 72 without error (`/runs/batches/hours_high.json`).

## Next, in order

1. If `results/removal_calibration/measures.csv` has no `M2_state_vs_random_hours` rows with
   `setting` like `s=2.0 p=0.5`, (re)run the measures on Modal (about 10–40 min, 8 CPUs):
   `MODAL_PROFILE=andreasback2390 modal run scripts/modal_runs.py::measures`
   It overwrites `results/removal_calibration/runs.csv` and `measures.csv` (intended).
2. `.venv/bin/python scripts/planted_checks.py` → `results/removal_calibration/planted_checks.json`
   (B: smallest p at which M2 sees the habit at s = 2 in all three models, or none; C: whether Δmask
   tracks the habit). The rules are in `plan.md`; the script only applies them.
3. Write the B and C results into the README (new section after the 7 Dec part-A section), update
   `status.md` (Status stays active until Matteo decides on part D), commit, push.
4. Close the Modal ledger row: `python3 ~/.claude/skills/modal/scripts/ledger.py done 12-3
   --app-id ap-I46YwzJqJP5qp29J7iuoMk --app-id ap-SYq6ku8FOkeIuzUukNbflz --app-id
   ap-GL6bqQL0y2XUvCIrlfstxw --app-id ap-fvz6Shw1SZDq6lHU5DiBrR --app-id
   ap-vblKp20ieYVKEzZOj5q1uT --app-id <measures app id from its log>`.
5. Tell Matteo: part A (already summarised in the README) and parts B and C. Ask whether to run
   part D (sepsis: risk and calibration under thinning, 36 runs) before writing its rules.
6. Delete this file once 1–4 are done and note the outcome in `status.md`.

## Needs

Modal CLI with profile `andreasback2390` (credit about 21 USD left on 7 Dec; volume
`missingness-runs`). The team `.venv` (pandas). Skills: `modal`.

## Pitfalls already hit

- Don't wrap `modal run --detach` in `timeout`: the `readout` orchestrator lost its summary file
  when its client was killed (the workers finished). Launch long batches as background jobs.
- The shell is zsh: `for n in $list` does not split words; use `bash -c` for such loops.
- Sign conventions: our readouts are logit(perturbed) − logit(clean) (negative = risk falls);
  Luca's lead L is the opposite sign.
- The public page (https://claude.ai/artifact/7y3omz2HMjbUSyw41xV5a7) is shared publicly: republish
  with `shared_live: "public"` and `artifact_title`, from `results/removal_calibration/
  rq2_luca_and_us.html`, and keep `dataset_Probe/docs/notes/10_rq2_luca_and_us.html` identical.
