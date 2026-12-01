# Contributing

## Branches

Cut branches from `develop` and open pull requests against `develop`. `master` is updated
from `develop` in a single merge, and is not a target for feature work.

## What runs on a pull request

| Check | What it does |
|---|---|
| `ruff check` | A pinned ruff, over `E`, `W`, `F`, `I`, `UP`, `B`, `C4`, `SIM`, `RET` and `RUF`. Third-party files keep a narrower set; see `per-file-ignores` in `pyproject.toml`. |
| `pytest` | The unit suites, minus the ten that need PyRosetta. |
| `mkdocs build --strict` | Builds the documentation site. A broken link fails it. |

The docs job also regenerates `docs/ref/advanced-settings.md` from
`src/config/settings.py` and fails if the committed page differs.

## Running the tests

```bash
python -m pytest tests/
```

Ten suites reach PyRosetta, which is licensed and not on PyPI, so they skip on a plain
interpreter and on the hosted runner: `test_mpnn_sampler_parity`, `test_run_seed`,
`test_anti_hotspot_contact_radius`, `test_anti_hotspot_penalty`, `test_binder_length`,
`test_ipsae`, `test_motif_fidelity`, `test_original_functions`,
`test_partial_positions_required` and `test_provenance`.

**Run the full set inside the container before merging anything that touches scoring,
the interface metrics or `functions/`.** A green check on the hosted runner covers 516 of
526 tests, and the gap is exactly the code every filter decision rests on. It hides real
defects: the missing `BiopythonWarning` import in `functions/__init__.py` broke
`from functions import *` -- and so the whole `bindcraft.py` entry point -- on every
machine that has PyRosetta, while passing here for months.

A test that imports from `src` needs `pytest.importorskip("pyrosetta")` at the top, above
the import.

## Adding a setting

Add it to the relevant dataclass in `src/config/settings.py`, with a comment saying what
it is for and what it cannot do. That comment is the documentation:
`tools/gen_advanced_settings_docs.py` reads it into the advanced-settings reference. Then
regenerate the page:

```bash
python tools/gen_advanced_settings_docs.py --out docs/ref/advanced-settings.md
```

## Adding a loss term

See [Add a loss term](docs/howto/add-a-loss-term.md), which covers the callback shape, the
four mistakes that produce a term which silently does nothing, and the column bookkeeping.

## Adding a column

`DataFrameManager.generate_dataframe_labels` and
`BinderDesigner._save_trajectory_statistics` are matched by position, so a label added in
one place needs a value at the same index in the other. `tests/test_dataframe_columns.py`
and `tests/unit/test_refactor_parity.py` guard the two entry points against drift.

## Documentation

The site is built from `README.md` and `docs/` by MkDocs. `website/` holds symbolic links
to them, so `README.md` is the home page and every relative link resolves the same way on
GitHub and on the site. Build it locally with:

```bash
pip install mkdocs mkdocs-material mkdocs-callouts
mkdocs build --strict
```

A new page needs an entry in `mkdocs.yml`'s `nav` and a link from `docs/index.md`.

## Commit messages

Say what is wrong before what changed, and write for someone who has not seen the work.
Introduce a new artifact before enumerating what it does, define a domain term where it
first appears, and enumerate lists as bullets rather than as a comma-joined sentence.
