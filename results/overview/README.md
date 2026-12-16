# Overview page: "Values or Habits?: what we found so far"

The findings of the whole project as one page, most important first: what changes in the
predictions when only the measurement pattern changes (RQ2), why the removal check missed it, how
big it is, what the pattern adds (RQ1), the five architectures (D31), gain against shift (RQ3),
the training fix (E8), the decisions still open, and where the work sits (branches, pull
requests). The written version of the same overview, with every experiment and its status, is
`docs/current/conclusions.md`.

- `template.html`: the page, with `__DATA__` where the data goes.
- `build_data.py`: reads the committed results, git, GitHub (`gh`), writes `data.json` and
  `index.html`. Every change is stored with its sign, so drops are drawn going down.
- `index.html`: the published page.

```bash
git fetch --all --prune
python results/overview/build_data.py
python scripts/plot_d31.py          # the D31 charts as images, in results/extension_models/
```

Published as https://claude.ai/artifact/WUQFMMemR4pD5f8ob7QvRj (private until shared; history in
`docs/current/pages.md`). Version 1 (16 Dec, morning) was a status page; version 2 is this
overview, rebuilt after Matteo's critique (plain title, a map of the sections, most important
first, short bullets, drops drawn going down).
