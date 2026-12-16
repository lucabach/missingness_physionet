# RQ2 status page, 16 Dec 2026

A status page for Matteo and the team: which branches and pull requests are open, what we ran
for RQ2, D31 with Luca's predictions H1-H4 (Transformer and TCN), the label registry, where the
research questions stand.

- `template.html`: the page, with `__DATA__` where the data goes.
- `build_data.py`: reads the committed results, git, GitHub (`gh`) and `docs/current/labels.md`,
  writes `data.json` and `index.html` (template plus data).
- `index.html`: the published page.

```bash
git fetch --all --prune
python results/rq2_status/build_data.py
python scripts/plot_d31.py          # the same D31 charts as images, in results/extension_models/
```

Published as https://claude.ai/artifact/WUQFMMemR4pD5f8ob7QvRj (private until shared; history in `docs/current/pages.md`).
