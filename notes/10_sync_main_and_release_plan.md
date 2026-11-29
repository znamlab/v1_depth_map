# Plan: Sync `main` and `release/paper` Branches

**Date:** 2026-11-29
**Goal:** Bring `main` as close as possible to `release/paper` (cherry-picking release improvements while keeping internal/exploratory material and `main`-specific settings), then update `release/paper` with the latest analysis, stats, `FrameIndex` sync, `cottage_analysis` pin, data package, and a new release tag.

---

## 1. Current Branch State (Snapshot 2026-11-29)

- **Merge base (`git merge-base main release/paper`):** `32ee8e1` (merged into `release/paper` at `6854b77`).
- **`main`** (`d14e32a`, 5 commits ahead of `origin/main`, **not pushed**, + dirty working tree):
  - `6cb79f3` — `[minor] Figshare upload: Slurm job sending the data package over FTPS` *(keep on `main` only)*
  - `57eb55d` — `[stats] Table S1: add size control and eye tracking rows`
  - `370e107` — `[stats] Bootstrap p-values: 20,000 resamples for Fig 3, 4E and S8D/F`
  - `8ad75eb` — `[stats] Fig S6C-D: export actual vs virtual running speed correlation`
  - `f9303f7` — `[stats] Fig S4: hierarchical bootstrap over sessions for size control`
  - `d14e32a` — `[stats] Open loop: 36 sessions, refit of stale 2024 fits, FrameIndex resync` (committed 2026-11-29: `MANUSCRIPT_STATS.md`, `manuscript_stats.tex` and the 16 `generated/*.yaml`; 299 macros, 58 changed). These stats were generated **with the three `release/paper` Fig 2 files below in place**, so the Fig 2 numbers of `d14e32a` come from notebook versions that only enter `main`'s history with `554bfb2` / `9bdd87a`.
  - **Dirty working tree on `main`:**
    - `v1_depth_map/figure_utils/rsof_threshold.py`, `v1_depth_map/figures/figure2_openloop.ipynb`, `v1_depth_map/figures/figure2_rsof_integration.ipynb`: already byte-for-byte identical to `release/paper` (`554bfb2` / `9bdd87a`).
    - `FIGURES_README.md`: status table of the 2026-11-29 pipeline run (not part of `d14e32a`).
    - `v1_depth_map/figures/figsupp1_vis_stim_sync.ipynb`, `v1_depth_map/figures/figsupp3_depth_pop.ipynb`: kernelspec metadata only.
    - Untracked: `FIGSHARE_DESCRIPTION.md`, `notes/09_openloop_protocol_fix_plan.md`, `notes/10_sync_main_and_release_plan.md`.
- **`release/paper`** (`2c56e28`, tagged `v3.0.0`, 21 non-merge commits ahead of `32ee8e1`).

---

## 2. Settled Decisions & Critical Guardrails

1. **Default figures/analysis root on `main`:** `/Volumes/BlackPasspo/v1_depth_map/analysis` locally.
   - `554bfb2`'s `paths.get_analysis_root()` returns `Path(processed).parent / "analysis"`, which resolves to `/Volumes/BlackPasspo/v1_depth_map/analysis` when `processed` is `/Volumes/BlackPasspo/v1_depth_map/processed`.
   - **This default is wrong on NEMO; settled 2026-11-29 (option A): point the variable at the existing folder.** On NEMO the processed root is `/nemo/lab/znamenskiyp/home/shared/projects`, so the default would be `/nemo/lab/znamenskiyp/home/shared/analysis`, a lab-wide folder outside any project (it does not exist today). The NEMO figure caches already live in `/nemo/lab/znamenskiyp/home/shared/projects/v1_manuscript_figures/ver_rev1`. **Set `V1_DEPTH_MAP_ANALYSIS_ROOT=/nemo/lab/znamenskiyp/home/shared/projects/v1_manuscript_figures/ver_rev1` on NEMO**: nothing is moved and the scripts that hard-code that path keep working; the folder keeps the name `ver_rev1`. Set the concrete path **only** in the `v1_depth_map` conda env on NEMO (`conda env config vars set V1_DEPTH_MAP_ANALYSIS_ROOT=... -n v1_depth_map`, then re-activate). Tracked `.sbatch` files must not contain the lab path (`7a933e7` removed lab-specific paths from the wrappers, and they should stay identical to `release/paper`): after `conda activate`, they only assert that the variable is set, `: "${V1_DEPTH_MAP_ANALYSIS_ROOT:?must be set}"`. A job that misses the variable would otherwise silently fall back to the lab-wide default. One-off job scripts in untracked NEMO job folders may export the path directly. This must be in place before any NEMO run with the new `paths.py`.
   - **Local migration, settled 2026-11-29 (option b): move without a symlink.** BlackPasspo is exFAT (no symlinks). Right after `554bfb2` is cherry-picked, move `/Volumes/BlackPasspo/v1_depth_map/processed/v1_manuscript_figures/ver_rev1` → `/Volumes/BlackPasspo/v1_depth_map/analysis` (same volume, a rename). No `V1_DEPTH_MAP_ANALYSIS_ROOT` is set locally: the default of `get_analysis_root()` is then correct. The nine files on `main` that hard-code `v1_manuscript_figures` (listed in Phase 1) and the other branches stop finding their caches; they are frozen or reviewer material and are fixed only when next needed. NEMO keeps its folder in place with the variable (below), so local and NEMO layouts differ.
   - **Other caches change location too** (inventory to complete in Phase 1; the 19 Nov packaging already encodes the old → new mapping):

     | Cache | Location on `main` today | Location after `554bfb2` / `9bdd87a` | Action |
     | :--- | :--- | :--- | :--- |
     | Figure caches and outputs | `processed/v1_manuscript_figures/ver_rev1/` | `<analysis>/` | move + symlink (above) |
     | Eye tracking (`all_data.pkl`, `example_dlc_res.pkl`) | `processed/<project>/Analysis/eye_tracking/` | `<analysis>/eye_tracking/` | legacy folder is still read; **verify** with a `figsupp2_speed` run, do not set `RELOAD_EYE_CACHE` (needs raw camera data) |
     | `psth_crossval.pkl`, `rs_stats.pkl` | next to each `neurons_df.pickle` | `<analysis>/per_session/<session>/` for new writes | existing files next to `neurons_df` are still read, never rewritten there; nothing to move, but a recompute now lands in `per_session/` and takes precedence |
     | Pipeline status table | `FIGURES_README.md` in the repository (tracked) | `<analysis>/FIGURES_README.md` | **settled 2026-11-29 (option A): delete the tracked copy on `main`**; the status table lives with the caches, as on release. Update `CLAUDE.md` ("status goes to `FIGURES_README.md`") |
     | Fig S10 `cache_gratings` | unchanged on `main` (`fff0516` is skipped) | — | none on `main`; rebuilt on `release/paper` (Phase 3) |

   - Update `CLAUDE.md` and `notes/` references to `FIGURES_VERSION` / `ver_rev1`.
2. **Fig S10 frame-level grating models (`fff0516`):** **Keep on `main`, omit on `release/paper`.**
   - Skip `fff0516` during Phase 2 so `main` retains `sftf_running_models.py`, `sftf_running_models.sbatch`, the frame-level panels in `figsupp10_gratings.ipynb`, and their 24 exported macros (299 total metrics on `main` vs 275 on `release/paper`).
3. **`pyproject.toml` on `main` (`3ce7981`):** Keep `[tool.uv.sources]` editable `../cottage_analysis` and SSH/unpinned lab deps on `main`; take only `requires-python = ">=3.12"`, `opencv-python`, `authors`, and `git_describe_command`. Keep HTTPS commit pins on `release/paper` only.
4. **Blocking sync guardrail (`3ce7981` `v1_depth_map/__init__.py`):**
   - **Do NOT take `v1_depth_map/__init__.py` from `3ce7981` onto `main`.** That commit adds both projects to `ROW_MATCHED_PROJECTS` (with only `PZAG22` matched by `FrameIndex`), which would break alignment with the Step 2f `FrameIndex` refits for 13 sessions + `PZAH10.2f_S20230908` (one monitor frame off on every local re-sync).
   - **Reverse it on `release/paper` in Phase 3** once the refitted data go into the release data package, and rewrite the frame-matching note in `README.md`.
5. **Cherry-pick into `release/paper` (do NOT merge `main`):** Merging `main` into `release/paper` would pull in `notes/`, `figshare_upload.sbatch`, or `fff0516` conflicts.
6. **Commit approvals (`CLAUDE.md`):** Ask for confirmation before committing (or confirm upfront whether Phase 2 cherry-picks are approved as a batch while still asking before every new/manual commit).
7. **Safety net:** create `main-pre-sync` at `d14e32a` before Phase 2 (`main` is 5 commits ahead of `origin/main` and unpushed), and decide whether to push `main` first.
8. **Commit hook:** the pre-commit hook is wired to `/Users/blota/miniconda3/bin/python`, which has no `pre_commit` module. `git cherry-pick` does not run it, but every manual commit of Phases 2 and 3 fails until it is reinstalled (`pre-commit install` from an environment that has it, e.g. `/Users/blota/miniconda3/envs/3d-vision/bin/pre-commit install`). Fix it in Phase 1; until then hooks have to be run by hand before a `--no-verify` commit, as was done for `d14e32a`.
9. **Separate environment for `release/paper`:** never `uv sync` the release branch in the repository's `.venv` — it would replace the editable `../cottage_analysis` with the HTTPS-pinned build. Phase 3 runs in a `git worktree` of `release/paper` with its own `.venv`.
10. **Decisions that were open (all settled 2026-11-29):**
    - ~~NEMO value of `V1_DEPTH_MAP_ANALYSIS_ROOT`.~~ **Settled 2026-11-29 (option A):** `/nemo/lab/znamenskiyp/home/shared/projects/v1_manuscript_figures/ver_rev1`, the existing folder; no move on NEMO.
    - ~~Tracked `FIGURES_README.md` on `main`.~~ **Settled 2026-11-29 (option A):** delete it; no `--status-file` in the normal runs.
    - ~~`include_treadmill_only` (`9bdd87a` / `22ec76a`).~~ **Settled 2026-11-29:** the motor-only Fig 3 variant (`fig_depth_cells_with_motor_only*.svg`) is not needed any more; take the removal.
    - ~~`README.md` on `main` after Phase 2 describes the release until Phase 3 rewrites it.~~ **Settled:** accept the stale README on `main` during Phases 2–3; the last step of Phase 3 brings the rewritten `README.md` back to `main`.

---

## 3. Commit Classification (`release/paper` vs `main`)

| Commit | Summary | Action on `main` |
| :--- | :--- | :--- |
| `cb320be` | Remove internal material (`notes/`, `CLAUDE.md`, `presentations/`, `revisions/`, etc.) | **Skip** (release-only pruning) |
| `ca12f15` | Carry over scale guard, Fig 3H example fits, test fix from `main` | **Skip** (already on `main`; take only 1-line `include_treadmill_only=False` drop in `test_export_cells.py` with `22ec76a`) |
| `1037b0e` | Remove one-off scripts; move `revision_sessions.py` and revision preprocessing | **Skip deletions**; mirror `revision_sessions.py` move to `v1_depth_map/revision_sessions.py` + compatibility shim |
| `554bfb2` | `paths.py` analysis root, `run_figures_pipeline.py` options, single cache builders | **Cherry-pick** (resolve conflict in `build_methods_dataset_tables.py` keeping `57eb55d`) |
| `9bdd87a` | Rebuild flags & single cache writers in 12 figure notebooks | **Cherry-pick** (resolve conflicts keeping `main`'s stats/analysis values — see §4) |
| `22ec76a` | `treadmill.py` uses listed motor sessions; trim `trial_averages.py` | **Cherry-pick** (+ 1-line `test_export_cells.py` cleanup) |
| `921c680` | `refit_treadmill_depth.py` & `refit_closedloop_depth.py` `--merge`; `--site other` | **Cherry-pick** |
| `fff0516` | Fig S10 without frame-level models; frames in `sftf_frames.py` | **Skip** (keep on `release/paper` only) |
| `bfb6f2d` | Bugfix: treadmill & simulation fits use paper's motor sessions from `revision_sessions` | **Cherry-pick** |
| `7a933e7` | Remove lab-specific paths from wrappers and docs | **Cherry-pick** |
| `3ce7981` | `README.md`, `LICENSE`, `.gitignore`, HTTPS pins, row matching, pipeline timeouts | **Partial cherry-pick (`--no-commit`)**: take `LICENSE`, `README.md`, `run_figures_pipeline.py`; `.gitignore` merged by hand (add the `schematics/*` exception, keep `main`'s ignore entries); partial `pyproject.toml` (`requires-python`, `opencv-python`); **exclude `v1_depth_map/__init__.py`** |
| `e798cbc` | `README.md`: note on exact numbers and frame matching | **Cherry-pick** *(frame-matching note will be updated in Phase 3)* |
| `a36380c` | `README.md`: cite bioRxiv preprint | **Cherry-pick** |
| `2d3a1c1` | `README.md`: platform test & frame matching note | **Cherry-pick** |
| `261ee4b` | `README.md`: simplify | **Cherry-pick** |
| `99dd6c4` | Pipeline: 4 h reload limit, run `figsupp5_rsof` last | **Cherry-pick** |
| `f67e075` | `pyproject.toml`: only `vX.Y.Z` tags define package version | **Cherry-pick** |
| `ea48f0a` | Authors in `LICENSE`, `README.md`, `pyproject.toml` | **Cherry-pick** |
| `0c17976` | `.python-version` (`3.12`), `README.md` memory table, skip dependents on failure | **Cherry-pick** |
| `2c56e28` | `README.md` shorten + `REANALYSIS.md` | **Cherry-pick** |

---

## 4. Execution Checklist

### Phase 1 — Snapshot `main` and Prepare Cache Folder
- [x] Commit last night's 36-session / `ast_neuropil=False` / `FrameIndex` stats as a snapshot on `main`: `d14e32a` (stats only; `FIGURES_README.md` not included).
- [x] Create the backup branch `main-pre-sync` at `d14e32a`; decide whether to push `main`. *(Done 2026-11-29: `main-pre-sync` → `d14e32a`. Decision: `main` is **not** pushed.)*
- [x] Reinstall the pre-commit hook (guardrail 8) and check it starts on a dummy `git commit --dry-run`. *(Done 2026-11-29: `pre-commit install` from the `3d-vision` env; the hook now starts and passes on an empty index.)*
- [x] Revert the 3 already-copied Fig 2 files (`rsof_threshold.py`, `figure2_openloop.ipynb`, `figure2_rsof_integration.ipynb`) so `554bfb2` and `9bdd87a` apply cleanly (they bring back byte-identical content). The kernelspec-only diffs in `figsupp1_vis_stim_sync.ipynb` / `figsupp3_depth_pop.ipynb` predate this work: revert or keep, user's call (`9bdd87a` touches `figsupp1`, so a conflict is possible if kept). *(Done 2026-11-29: the three files were byte-identical to `release/paper` and are reverted to `main`'s versions. The kernelspec diffs in `figsupp1` / `figsupp3` are left in place, undecided.)*
- [x] **Revert the modified `FIGURES_README.md` before Phase 2** (`git checkout -- FIGURES_README.md`; it was left out of `d14e32a`, and a dirty copy can block or confuse the cherry-pick of `554bfb2`). The 29 Nov run status it holds is recorded in `notes/09_openloop_protocol_fix_plan.md`. The tracked file is then deleted in its own commit in Phase 2, after `554bfb2`. *(Done 2026-11-29; a copy of the 29 Nov status table is saved as `ver_rev1/FIGURES_README.md` on BlackPasspo, where the new pipeline will write it.)*
- [ ] Untracked files (`notes/09_openloop_protocol_fix_plan.md`, `notes/10_sync_main_and_release_plan.md`, `FIGSHARE_DESCRIPTION.md`) can be committed separately or left untracked during Phase 2; they do not block cherry-picks. Note that the message of `d14e32a` cites `notes/09_...`, which is still untracked.
- [x] Migrate the local figure caches on `/Volumes/BlackPasspo` (decision 1): **settled 2026-11-29 — option (b), move without a symlink, done in Phase 2 at the moment `554bfb2` lands** (BlackPasspo is exFAT and has no symlinks, so the original "move, then symlink back" is impossible). Nothing is moved in Phase 1: until `554bfb2` is on `main`, the code still reads `ver_rev1`. Accepted consequence: after the move, the files below, which hard-code `v1_manuscript_figures`, and the other branches (`revisions/*`, `main-online`, `main-pre-sync`) no longer find their caches until edited or until the folder is moved back.
  - `v1_depth_map/additional_analysis/rsof_integration.ipynb`
  - `v1_depth_map/presentations/treadmill_20260521_senses_in_motion.ipynb`
  - `v1_depth_map/revisions/treadmill_controls/fig_reviewer_treadmill_halves.ipynb`
  - `v1_depth_map/revisions/treadmill_controls/fig_reviewer_simulation_recovery.ipynb`
  - `v1_depth_map/revisions/sftf/sftf_exploratory_analysis.ipynb`
  - `v1_depth_map/revisions/running_tuning/plot_running_tuning.py`
  - `v1_depth_map/revisions/multi_depth.ipynb`
  - `v1_depth_map/precompute_data/generate_si_metadata.py` — fixed by `7a933e7` (reads through `get_figures_roots`)
  - `v1_depth_map/precompute_data/sftf_grating_cells.py` — docstring only, the code already goes through the figures root
- [x] Complete the cache inventory of decision 1 against the 19 Nov packaging mapping (eye tracking, per-session caches, status table, any `fig_subdir` that differs). *(Done 2026-11-29 from the path-related lines of `554bfb2`, `9bdd87a`, `22ec76a`, `921c680`, `bfb6f2d`, `7a933e7`: the only relocations are the three already listed (eye tracking, per-session caches, status table). All other caches keep the same sub-paths under the figures root (`fig1/`, `fig2/`, `supp/`, `rf_supp/`, `rf_*`, `rsof_supp_bootstraps.pkl`, `decoder_df_all.pickle`). Eye tracking: both legacy files exist in `processed/hey2_3d-vision_foodres_20220101/Analysis/eye_tracking/` and `load_eye_tracking_cache` falls back to them when the new folder is empty, so no copy is needed; do not run `--reload` blindly on `main`, since it may switch on `RELOAD_EYE_CACHE`, which needs raw camera data. `7a933e7` also makes `make_depth_tuning_raster`-style scripts read `fig1/results_all_psth.pickle` through `get_figures_roots`.)*
- [x] NEMO: set `V1_DEPTH_MAP_ANALYSIS_ROOT=/nemo/lab/znamenskiyp/home/shared/projects/v1_manuscript_figures/ver_rev1` (conda env config var only; tracked sbatch files just assert the variable is set, decision 1); no folder is moved. Then refresh that folder from BlackPasspo — the NEMO figure caches and the per-session `psth_crossval.pkl` / `rs_stats.pkl` are still the pre-fix ones (needed again in Phase 3). Back up the NEMO files that get overwritten. *(Done 2026-11-29 15:03. Variable set with `conda env config vars set` in the `v1_depth_map` env and confirmed after activation. Uploaded from BlackPasspo: the 15 rebuilt figure caches (`decoder_df_all.pickle`, `fig1/` ×2, `fig2/` ×3, `supp/results_all_rs_supp.pickle`, `rsof_supp_bootstraps.pkl`, the 5 `rf_*_spks.pkl`, `rf_supp/` ×2), all sizes equal to local; the 7 files that existed are kept as `.bak_20261129_pre_refresh`. Also the 15 `psth_crossval.pkl` and 14 `rs_stats.pkl` of the refit sessions, sizes equal; the old ones are `.bak_pre_refit`. The NEMO folder was far staler than assumed (mostly June–July files, no `_spks` RF caches before this); everything else in it — `cache_gratings/`, figures, the 85 GB `fig2/decoder_results_openloop.pickle`, the non-`_spks` RF caches — was not touched and is still old.)*

### Phase 2 — Cherry-Pick from `release/paper` onto `main`
- [x] **Mirror `revision_sessions.py` location** (without taking `1037b0e` deletions): *(`e4b0d71`; the shim also holds `MOTOR_ONLY_V1_SESSIONS`, which the release dropped in the move.)*
  - Move `v1_depth_map/revisions/revision_sessions.py` → `v1_depth_map/revision_sessions.py`.
  - Keep a compatibility shim at `v1_depth_map/revisions/revision_sessions.py` re-exporting `sessions`, `EXCLUDED_SESSIONS`, and keeping `MOTOR_ONLY_V1_SESSIONS` (verified imports: `copy_revision_data.py`, `copy_v1_figures_data.py`, `multi_days.ipynb`, `multi_depth.ipynb`, `preprocess_rev_sessions.ipynb`).
- [x] Cherry-pick `554bfb2`: *(`9e712d7`; conflicts in `build_methods_dataset_tables.py` (kept `57eb55d` rows) and `eye_tracking_cache.py` (add/add, release version taken, a superset of `main`'s). Its message carries a duplicate `Co-Authored-By` line.)*
  - Resolve conflict in `v1_depth_map/figure_utils/build_methods_dataset_tables.py` keeping `main`'s size control & eye tracking rows (`57eb55d`).
- [x] **Move the local caches right after `554bfb2`** (decision 1, option b): check no process is reading the folder (NEMO upload, notebooks), then `mv /Volumes/BlackPasspo/v1_depth_map/processed/v1_manuscript_figures/ver_rev1 /Volumes/BlackPasspo/v1_depth_map/analysis`; confirm `paths.get_analysis_root()` returns that folder and that `fig1/neurons_df_all.pickle`, `fig2/decoder_results.pickle` and `FIGURES_README.md` are found there. The sibling folders `ver11`–`ver13`, `fonts`, `sanity_plots` stay in `v1_manuscript_figures/`. *(Done 2026-11-29 ~16:00: the folder is now `/Volumes/BlackPasspo/v1_depth_map/analysis`; threshold and decoder cache read back through the new `paths.py`.)*
- [x] Delete the tracked `FIGURES_README.md` on `main` in its own commit (`git rm FIGURES_README.md`, decision 1) and update the `CLAUDE.md` line that says the status goes to `FIGURES_README.md`. *(`d12682f`.)*
- [x] Cherry-pick `9bdd87a`: *(`c07b68d`; one conflict in `figsupp6_openloop.ipynb` (release lines for the cache call, `8ad75eb` export kept). All three checks below pass; 8 of the 11 notebooks are identical to the release tip, the others differ only by `main`'s 20,000 resamples and the Fig S6 export. The pre-existing kernelspec edits of `figsupp1` / `figsupp3` blocked the pick and were dropped on the user's instruction.)*
  - Resolve notebook conflicts **always keeping `main`'s analysis/stats values**.
  - Verify afterwards:
    - `20,000` bootstrap resamples in `figure3_depth_cells.ipynb`, `figure4_receptive_fields.ipynb`, `figsupp8_multidepth_receptive_fields.ipynb`.
    - `resample_cols=["session"]` in `figsupp4_size_control.ipynb`.
    - Actual vs virtual running speed correlation export in `figsupp6_openloop.ipynb`.
- [x] Cherry-pick `22ec76a`, plus drop `include_treadmill_only=False` in `v1_depth_map/stats/tests/test_export_cells.py` (from `ca12f15`) (motor-only Fig 3 variant dropped, settled 2026-11-29). Known side effect: it removes `trial_averages.load_trial_averages`, still called by the frozen `presentations/decoder_treadmill_cut.ipynb` (acceptable, frozen folder). *(`2b1a1ef`.)*
- [x] Cherry-pick `921c680`. *(`5f5f138`.)*
- [ ] *(Skip `fff0516`.)* Checked: no later commit (`bfb6f2d`, `7a933e7`, `3ce7981`, `99dd6c4`, `0c17976`, `2c56e28`) touches a file that `fff0516` adds or deletes, so skipping it does not break the remaining cherry-picks.
- [x] Cherry-pick `bfb6f2d`. *(`b7b8b3f`; the motor session list becomes `PZAG16.3c_S20250401`, `PZAG17.3a_S20250402`, `PZAG22.1a_S20260128`, `PZAH17.1e_S20250403`.)*
- [x] Cherry-pick `7a933e7`. *(`5a736e0`; two lines kept as on `main`: the `revisions/preprocess_rev_sessions.ipynb` path in `rerun_simulation_tdecay2_areanorm.py` and the `notes/01_preprocessing.md` pointer in `calculate_rs_stats.py`. Wrappers must now be submitted from their own folder, which needs a `logs/` directory.)*
- [x] Partial cherry-pick `3ce7981` (`--no-commit`): *(`2eeab6e`; `uv.lock` regenerated, only the Python < 3.12 variants dropped, a dry-run sync changes no installed package.)*
  - Keep `LICENSE`, `README.md`, `run_figures_pipeline.py`.
  - **Merge `.gitignore` by hand, do not take it verbatim.** `3ce7981` removes the entries `antigravity_output/`, `v1_depth_map/revisions/rf_multidepth/`, `depth_analysis_2p/`, `v1_depth_map/sfn/`, `v1_depth_map/ucl_neuro_symp_2923/`, `notes.py` and the two `!v1_depth_map/figures/schematic_gratings.*` exceptions. `antigravity_output/` and `v1_depth_map/revisions/rf_multidepth/` exist on disk on `main`, so the release file would flood `git status`. Take only the added lines (`# schematic panels drawn into the figures ...` and `!v1_depth_map/figures/schematics/*`) and keep every existing entry of `main`. Check `git status` is unchanged afterwards.
  - **Revert `v1_depth_map/__init__.py`** (do NOT re-enable `ROW_MATCHED_PROJECTS`).
  - In `pyproject.toml`, take `requires-python = ">=3.12"` and `opencv-python`; preserve `[tool.uv.sources]` editable `../cottage_analysis` and SSH/unpinned lab deps; run `uv lock` if needed. **Check the `uv.lock` diff before the verification run:** it must be limited to the `requires-python` / `opencv-python` change. If other packages re-resolve, the stats comparison below is confounded — pin them back or record the versions.
- [x] Cherry-pick `e798cbc`, `a36380c`, `2d3a1c1`, `261ee4b`, `99dd6c4`, `f67e075`, `ea48f0a`, `0c17976`, `2c56e28`. *(`262d1c9`, `6651daf`, `69131b2`, `0c0bfbc`, `348ea9e`, `7ff4953`, `a2d9d95`, `fb683c0`, `2413ad6`; all applied cleanly; `[tool.uv.sources]` and `__init__.py` untouched; `uv lock --check` passes. `main` is 18 commits ahead of `main-pre-sync`.)*
- [x] Update `CLAUDE.md` (and `notes/` where needed) to document `get_analysis_root()` (`/Volumes/BlackPasspo/v1_depth_map/analysis`) in place of `FIGURES_VERSION` / `ver_rev1`. *(Committed 2026-11-29 with `notes/02_processing_fits.md` and `notes/04_manuscript_figures.md`.)*
- [x] **Verify & regenerate stats on `main`:** *(Run 2026-11-29 16:34–17:25: 17/17 notebooks succeeded (`figure2_openloop` 18 min; the 105 min of the morning run was a one-off), stats compiled, 29 tests passed, 1 skipped. **Acceptance criterion met: no macro value differs from `d14e32a`** — `manuscript_stats.tex` differs only in its "Compiled at" line and the 16 YAML files only in `generated_at`. Regenerated stats committed as `22285a0`.)* **Phase 2 complete: `main` is 20 commits ahead of `main-pre-sync`, not pushed.**
  - Run `uv run pytest v1_depth_map/stats/tests/`.
  - Run `uv run python run_figures_pipeline.py` (without `--reload`, ~2.5 h, mostly `figure2_openloop` at ~105 min) against `/Volumes/BlackPasspo/v1_depth_map/analysis`. The status table goes to `/Volumes/BlackPasspo/v1_depth_map/analysis/FIGURES_README.md` (tracked copy deleted, decision 1).
  - **Acceptance criterion: zero macro changes relative to `d14e32a`** (`git diff d14e32a -- v1_depth_map/stats/manuscript_stats.tex` shows no changed macro value; 299 macros). `fff0516` is skipped and the analysis values of `main` are kept, so nothing should move. Investigate any difference before committing; YAML timestamps and provenance lines will change.
  - Commit the regenerated stats (they now match the committed notebooks).

### Phase 3 — Update `release/paper` and Ship New Release
- [ ] **Gate:** before anything is packaged or uploaded, the two manual items still open in `notes/09_openloop_protocol_fix_plan.md` must be done: visual inspection of the regenerated SVGs and review of the stats diff. The figures of the 29 Nov run have not been looked at yet.
- [x] **Gate 2 (decided 2026-11-29): the Fig S10 gratings chain is switched to FrameIndex matching first** (`notes/09_openloop_protocol_fix_plan.md`, section 6: adopt the NEMO regeneration `sftf_regen_frameindex_202611`, replace `cache_gratings/` and the six `neurons_df_sftf.pickle`, rerun Fig S10 and its stats on `main`). Otherwise the release would switch to FrameIndex matching while shipping row-matched gratings. The Fig S10 reload in the release run below then starts from the new files, and the package ships the new `neurons_df_sftf.pickle`. *(Done 2026-11-29: production replaced on BlackPasspo and NEMO, Fig S10 rerun, committed on `main` as `6381fde` together with the change of the panel F cut-off to 1/3. 35 `statRevGrat*` macros changed with the switch. Details and the fragility checks of panel F are in `notes/09`, section 6.)*
- [ ] Create a worktree of `release/paper` with its **own `.venv`** (guardrail 9: `git worktree add ../v1_depth_map_release release/paper`, then `uv sync` there).
- [ ] **Give the release worktree its own analysis root.** Copy `main`'s analysis root to `/Volumes/BlackPasspo/v1_depth_map/analysis_release` (the folder is 63 GB on 2026-11-29 including `.bak*` files and old outputs, about half of it the two copies of `rf_neurons_df_all_spks.pkl`; exclude `*.bak*` / `*backup*` from the copy; 225 GB free on BlackPasspo) and `export V1_DEPTH_MAP_ANALYSIS_ROOT=/Volumes/BlackPasspo/v1_depth_map/analysis_release` in **every** shell that runs release code. Without it `paths.get_analysis_root()` falls back to `/Volumes/BlackPasspo/v1_depth_map/analysis`, and the `figsupp10_gratings` reload would overwrite `main`'s `cache_gratings` with the `fff0516` layout (and `per_session/`, figures and the status table would be shared too). Before each run, print `get_analysis_root()` from the release environment and check it.
- [ ] Cherry-pick the analysis commits from `main` *(do NOT merge `main`)*:
  - `57eb55d` (Table S1 size control & eye tracking rows — omit `notes/`).
  - `370e107` (20,000 bootstrap resamples for Fig 3, 4E, S8D/F).
  - `8ad75eb` (Fig S6C–D running speed correlation — omit `FIGURES_README.md`).
  - `f9303f7` (Fig S4 hierarchical bootstrap).
  - `bdf69ce` (Fig 1J: offset y axis ending at the top tick; touches `figure1_depth_selectivity.ipynb` and its stats YAML — keep the release side for the YAML, as for the others).
  - **`6381fde` (Fig S10: FrameIndex-matched gratings chain + DSI cut-off 1/3 in panel F): port the notebook change by hand, do not take its stats.** The commit holds `figsupp10_gratings.ipynb` and four stats files in `main`'s 299-macro layout. On `release/paper` the notebook differs (`fff0516`: no frame-level models), so a plain cherry-pick conflicts. The five edited lines exist unchanged in the release notebook (checked 29 Nov): apply the same edits there — `DSI_THR = 0.3` → `DSI_THR = 1 / 3`; its comment and the panel F description "0.3: preferred response at least 1.86 times the null" → "1/3: preferred response at least twice the null"; the three labels `implied DSI > {DSI_THR:g}` → `{DSI_THR:.2f}`. Keep the release side for all stats files; the release run regenerates them. Expected on release after the run: panel F 120 depth-selective / 359 other cells, χ² p = 0.0335 (`statRevGratDirP`), panel E p = 0.92, as on `main`.
  - *(Skip `6cb79f3` `figshare_upload.sbatch`, `notes/`, and any `fff0516` reverts.)*
  - **Conflict rule for these cherry-picks: take code and notebooks, keep the release side for everything under `v1_depth_map/stats/` that is generated.** `57eb55d`, `8ad75eb` and `f9303f7` modify `MANUSCRIPT_STATS.md` and `manuscript_stats.tex`, which conflict with `fff0516`'s removal of the 24 Fig S10 macros; all four also touch `generated/*.yaml`. Resolve with `git checkout --ours -- v1_depth_map/stats/MANUSCRIPT_STATS.md v1_depth_map/stats/manuscript_stats.tex` and the same for conflicting `generated/*.yaml` (during a cherry-pick `--ours` is `release/paper`). Do not hand-merge numbers: the pipeline run below regenerates every release stat, committed once. The stats on release are therefore stale between these cherry-picks and that commit.
  - Modify/delete conflicts on files the release removed (`notes/06_manuscript_numbers_tracking.md` in `57eb55d`, `FIGURES_README.md` in `8ad75eb`): keep them deleted (`git rm`).
  - Do **not** cherry-pick `d14e32a` (stats only, 299-macro layout); its content is replaced by the regenerated release stats.
- [ ] **Switch `release/paper` to `FrameIndex` matching:**
  - Remove `ROW_MATCHED_PROJECTS` / `FRAMEINDEX_MATCHED_PREFIXES` from `v1_depth_map/__init__.py`.
  - Rewrite the frame-matching section of `README.md` (which currently describes row-number matching "as when the data were analysed").
  - The README no longer needs an exception for the gratings: with `6381fde` every figure, Fig S10 included, uses FrameIndex matching. Remove the sentences about results "computed with `FrameIndex` matching" that "change marginally when recomputed".
- [ ] **Bump `cottage_analysis` pin and update `README.md` timings:**
  - Pin `cottage_analysis` in `pyproject.toml` (and regenerate `uv.lock`) to **`de77258`** (`reviews` tip on 2026-11-29: `201324a` `iterate_fit` fix + `de77258` `plot_preferred_depth_hist` axis fix used by Fig 1J), or to a new tag pointing at it; do not move `v1_depth_map_resubmission`. `de77258` is local only: **push `cottage_analysis` `reviews` first**, the release installs it over HTTPS.
  - **Run `uv sync` again in the release worktree after the pin bump** (the first `uv sync`, at worktree creation, installed the old `c578506` pin), and check `uv pip show cottage_analysis` / the installed commit before `pytest` and the pipeline run below.
  - Update the per-notebook run times in `README.md` (`figsupp5_rsof`: ~230 min, `figsupp9_v1_depth_map`: ~225 min).
- [ ] **Regenerate and verify stats on `release/paper`:**
  - Run `uv run pytest v1_depth_map/stats/tests/`.
  - Run the pipeline in the release worktree so `stats_figsupp10_gratings.yaml`, `MANUSCRIPT_STATS.md`, and `manuscript_stats.tex` reflect the 36-session / `ast_neuropil=False` / `FrameIndex` data with `release/paper`'s 275-metric Fig S10. **"Without `--reload`" is only valid for caches copied from `main`'s analysis root.** The Fig S10 `cache_gratings` folder must be rebuilt (`RELOAD = True` in `figsupp10_gratings.ipynb`, minutes): it stores `grating_tuning_cells.csv`, which depends on the shared RS/OF threshold, and that moved with the refit (501 → 506 RS/OF neurons). Simplest safe option: `--reload` for `figsupp10_gratings` only, plain run for the rest, both against `analysis_release` (the copy made above), never against `main`'s analysis root.
  - Expected on release: the same values as `main` for the 275 shared macros.
  - Check `git diff main release/paper --stat` to confirm only intentional differences remain (removed internal/exploratory files, `fff0516`, `figshare_upload.sbatch`, HTTPS-pinned `pyproject.toml`/`uv.lock`).
- [ ] **Refresh data package, Figshare, and tag new release:**
  - **Where:** the package was assembled on NEMO and uploaded from there (`figshare_upload.sbatch`, item 27135029). The NEMO per-session data were refit there and are current, but the NEMO **figure caches** and the per-session `psth_crossval.pkl` / `rs_stats.pkl` are still pre-fix: refresh them from BlackPasspo first (Phase 1, last item), or assemble the `analysis/` part from BlackPasspo.
  - **What changes in the package:**
    - `processed/`: 42 `neurons_df.pickle`; 14 `neurons_df_spks.pickle` + `.json`; the new `fit_rs_of_tuning_gaussian_*.pickle` files (191 + 11); 15 recomputed `psth_crossval.pkl` (13 index-sync sessions, `PZAH10.2f_S20230908`, `PZAG3.4f_S20220504`) and 14 `rs_stats.pkl`. Also the six FrameIndex-matched `neurons_df_sftf.pickle` + `.json` of the grating sessions (`notes/09` section 6); `neurons_df_sftf_spks.pickle` is not shipped.
    - `analysis/`: all rebuilt caches (Fig 1, Fig 2 incl. the 36-session decoder table, Fig S5 bootstraps, Fig S6 table, RF caches, pairwise distances, FOV gradients), the Fig S10 `cache_gratings` rebuilt on release, and the regenerated figures.
    - `offline_database.json` (28 Nov snapshot: two protocol fixes, 36 open-loop sessions).
  - Re-run the release validation of 20 Nov on the new package (fresh clone, level 1 run from the package) before uploading.
  - Upload to Figshare, **replacing the existing item 27135029** (settled 2026-11-29: no separate new item). The FTP upload only adds files to the item, so the changed files have to be replaced there (delete the old copies or overwrite by name, then check the item's file list and sizes against the package manifest). Update `FIGSHARE_DESCRIPTION.md` to describe the new content (36 open-loop sessions, FrameIndex matching, date); the README data link stays the same.
  - **Bump the release tag** (settled 2026-11-29): tag the updated `release/paper` tip with the next version (e.g. `v3.1.0`); `v3.0.0` stays on `2c56e28`. The package version comes from `vX.Y.Z` tags only (`f67e075`), so tag before building anything that reports the version, and cite the new tag in `README.md` / `FIGSHARE_DESCRIPTION.md`. **Order:** commit the README / description edits that mention the new tag first, then create the tag on that commit, so the tagged snapshot carries the final `README.md`.
- [ ] **Bring the updated `README.md` back to `main`** (closes open decision 4): once the frame-matching section, the run times and the release/tag references are rewritten on `release/paper`, cherry-pick that `README.md` commit (or `git show release/paper:README.md > README.md` and commit, with approval) onto `main`, so both branches carry the same, accurate README. Same for `REANALYSIS.md` if it changed. Until then `main`'s README describes row matching and the old timings.
- [ ] Final check: `git diff main release/paper --stat` shows only the intended differences (see above), and remove the `analysis_release` copy and the release worktree once the package is uploaded.
