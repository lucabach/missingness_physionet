# Handoff: part D of the risk-readout plan (7 Dec 2026)

For an agent with no memory of the session that started this. Read `plan.md` (part D rules) and
`status.md` first. Repo: team repo `missingness_physionet`, branch `matteo/removal-calibration`
(push after every commit; never push `main`; commits without AI trailers, team rule).

## Done and verified

- Parts A, B, C: finished, rules applied, results in `results/removal_calibration/README.md`
  (two 7 Dec sections). Committed and pushed.
- Part D: rules committed before any run, code tested (`scripts/sepsis_readout.py`,
  `tests/test_sepsis_readout.py`), smoke test passed, 36 sepsis runs launched on Modal (folder
  `/runs/sepsis` of volume `missingness-runs`, workspace `andreasback2390`).

## Next, in order

1. Check the runs: `MODAL_PROFILE=andreasback2390 modal volume ls missingness-runs /batches`
   (`sepsis.json` lists errors). If it is missing, check that each of the 36 run folders has
   `perturbed/thin_seed{0,1,2}.json`, plus `thin_chpattern_*` and `thin_chvalues_*` for the
   forward-fill `all` runs and `thin_chpattern_*` for the add-back runs. Use `bash -c` for loops.
   Rerun only missing ones with `train_sepsis` (it skips finished training).
2. `MODAL_PROFILE=andreasback2390 modal run scripts/modal_runs.py::sepsis_results` →
   `results/removal_calibration/sepsis_readout.csv`, `sepsis_calibration.csv`, `sepsis_verdict.json`.
3. Write the part D result into the README (new section after the parts B and C section): rules 1–3,
   K_h2 as exploratory, the caveats in the plan. Update `status.md`, commit, push.
4. Close the Modal ledger row 12-3: `python3 ~/.claude/skills/modal/scripts/ledger.py done 12-3`
   with `--app-id` for each of ap-I46YwzJqJP5qp29J7iuoMk, ap-SYq6ku8FOkeIuzUukNbflz,
   ap-GL6bqQL0y2XUvCIrlfstxw, ap-fvz6Shw1SZDq6lHU5DiBrR, ap-vblKp20ieYVKEzZOj5q1uT,
   ap-jql6oJiMqwLXzecCAyepbZ, ap-QgBo6QfkLKbFkQMx7kA9Nq and the sepsis app (its id is in
   `modal app list`).
5. Tell Matteo the part D result; the next steps are in the plan ("Also open").
6. Delete this file when 1–4 are done and record the outcome in `status.md`.

## Pitfalls already hit

- Don't wrap `modal run --detach` in `timeout`: an orchestrator lost its summary when its client
  was killed (the workers finished). Launch long batches as background jobs.
- zsh does not split `for n in $list`; use `bash -c`.
- Our readouts are logit(perturbed) − logit(clean) (negative = risk falls); Luca's lead L has the
  opposite sign.
- The public page (<https://claude.ai/artifact/7y3omz2HMjbUSyw41xV5a7>): republish with
  `shared_live: "public"` and `artifact_title`, from `results/removal_calibration/rq2_luca_and_us.html`,
  keeping `dataset_Probe/docs/notes/10_rq2_luca_and_us.html` identical.
