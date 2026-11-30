# Release of the revised analysis: what is left

**Updated:** 2026-11-30, 16:30. This note replaces the long sync plan (Phases 1–3, commit
classification, cherry-pick log). The full version is in git history (`4cc611e`) and in
`/Volumes/BlackPasspo/agent_cache/notes_backup/10_sync_main_and_release_plan.full_20261130.md`.
The lasting facts about the refits and frame matching are in `notes/02_processing_fits.md`, §9.

Delete this note once the release is tagged and pushed.

## 1. State

- **`main`**: `a8aa635`, **not pushed** (user decision); backup branch `main-pre-sync` at
  `d14e32a`. 299 stats macros.
- **`release/paper`**: `a6334b2`, 15 commits ahead of origin, clean, **not pushed**. Worktree
  `/Users/blota/Documents/code/v1_depth_map_release` with its own `.venv`
  (`uv sync --extra figure`). 275 macros, all equal to `main`; the 24 `statRevGrat…Shift…`
  macros exist on `main` only.
- **`cottage_analysis`**: `reviews` at `de77258`, pushed; pinned by the release.
- **Code differences between the branches are intentional**: the release has no internal
  material (`notes/`, `revisions/`, presentations), no frame-level grating models in Fig S10,
  HTTPS-pinned dependencies.
- **Data package** on NEMO,
  `/nemo/lab/znamenskiyp/home/shared/published_data/v1_depth_map/science_resubmission`:
  `processed/` refreshed on 30 Nov (121 files recopied, 232 added, 45 removed, 9,791 manifest
  rows, 372.9 GB), row-matched leftovers dropped from the package copies, new sanitised
  `offline_database.json` (36 open-loop sessions). Everything replaced or removed is in
  `data_package_build_202611/removed_from_package/rebuild_20261130/`; scripts, listings and
  logs in `data_package_build_202611/rebuild_20261130/`. `raw/` is unchanged. `analysis/` is
  still the 20 Nov content.

To run the release code locally:

```bash
cd /Users/blota/Documents/code/v1_depth_map_release
export PATH=$HOME/.local/bin:$PATH
export V1_DEPTH_MAP_ANALYSIS_ROOT=/Volumes/BlackPasspo/v1_depth_map/analysis_release
uv run python -c "from v1_depth_map import paths; print(paths.get_analysis_root())"  # must end in analysis_release
uv run python run_figures_pipeline.py [--notebooks NAME.ipynb]
```

Never run release code without that variable: it would read and write `main`'s `analysis/`.
Never `uv sync` the release branch in the repository's own `.venv`.

## 2. Still to do

Each step from 2 on needs the user's explicit go-ahead.

1. **Validation run on NEMO** (job `65459888`, started 30 Nov 14:34, expected about 5.5 h):
   full `--reload` of the release at `cd5f0da` on the package, into
   `data_package_build_202611/validation/analysis_r2`; status in
   `validation/runs/reload_r2/FIGURES_README.md`. Check: 17/17 notebooks, stats equal to the
   committed release stats (`validation/jobs/compare_stats.py`), `raw/` and `processed/` not
   modified by the run.
2. **Refill the package `analysis/`** from that run (as `fill_analysis.sbatch` did on 20 Nov,
   but move the old folder aside instead of refusing), then rerun Fig S5, S6, S9 and S10 there
   with the final code (`a6334b2`: figure-only changes made after the validation started) and
   rebuild `MANIFEST_analysis.tsv`.
3. **Package `README.md`** on NEMO: check it against the new content (dates, 36 open-loop
   sessions, no frame-matching caveat).
4. **Figshare**: upload replacing the content of item 27135029 (the FTP upload only adds files,
   so changed and removed files must be replaced or deleted there; check the item's file list
   against the manifests). Update `FIGSHARE_DESCRIPTION.md` (untracked on `main`).
5. **Tag**: bump to the next version (e.g. `v3.1.0`); `v3.0.0` stays on `2c56e28`. Commit any
   README edit that cites the tag first, then tag that commit.
6. **Bring the release `README.md` (and `REANALYSIS.md` if changed) back to `main`.**
7. **Push** `release/paper` and the tag. `main` stays unpushed unless decided otherwise.
8. **Clean up** once the release is out: the release worktree and `analysis_release/`;
   `/Volumes/BlackPasspo/v1_depth_map/analysis_removed_20261129/` (31 GB of old figure caches);
   on NEMO the run folders listed in `notes/02` §9, `removed_from_package/`,
   `row_matching_rerun_202611/` and the validation folders.

## 3. Manuscript (manual, user)

- [ ] Look at the regenerated figures not yet checked: Fig 4, Fig S3, S8 (Fig 1, 2, S5, S6,
  S7, S9, S10 were looked at or edited on 29–30 Nov).
- [ ] Copy `manuscript_stats.tex`, the changed panels and the Table S1 numbers to Overleaf.
- [ ] Reword "depth-selective neurons had direction preferences similar to those of other
  neurons": Fig S10 panel F is now p = 0.0335 (panel E still p = 0.92), a result that depends
  on the cut-off and binning (`notes/02` §9). Give the 1/3 cut-off in the Fig S10 legend.
- [ ] Fig S7 legend: the example cell is unchanged (`PZAG17.3a_S20250402_83`); panel B now has
  a separate colour scale for the simulated data.

## 4. Decisions that still apply

- Cherry-pick between the branches, never merge `main` into `release/paper`.
- Stats files are regenerated on each branch, not cherry-picked.
- The release README carries no frame-matching caveat; the row-matched leftovers are removed
  from the package copies instead (`rebuild_20261130/dropped_columns_*.txt`,
  `dryrun/3_files_to_drop.tsv`). Production files keep them.
- Files written by the standard analysis pipeline ship in the package (fit pickles and the
  `neurons_df_for_*` intermediates of the refit sessions included).
- On NEMO, the `v1_depth_map` conda env sets `V1_DEPTH_MAP_ANALYSIS_ROOT` to
  `/nemo/lab/znamenskiyp/home/shared/projects/v1_manuscript_figures/ver_rev1`; tracked sbatch
  files only assert that it is set.
