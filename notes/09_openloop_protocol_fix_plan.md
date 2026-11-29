# Open-loop protocol fix, refit of stale 2024 fits, FrameIndex resync (Nov 2026)

**Dates:** 2026-11-27 to 2026-11-29. **State:** done except the items under "Still to do".
This note was condensed on 2026-11-29. The full working log (commands, job tables, per-step
checks) is kept outside the repository in
`/Volumes/BlackPasspo/agent_cache/notes_backup/09_openloop_protocol_fix_plan.full_20261129.md`.
The follow-up work on the branches and the release is in `notes/10_sync_main_and_release_plan.md`.

## 1. What was wrong

1. **Two open-loop sessions were missing from Fig. 2h–l and Table S1 (34 instead of 36).**
   The playback recordings of `PZAH10.2f_S20230606` (`R144736`) and `PZAH10.2f_S20230615`
   (`R174125`) had Flexilims `protocol = "SpheresPermTubeReward"`.
   `get_session_list.get_sessions(..., exclude_pure_closedloop=True)` reads that attribute, while
   Fig. S6c–d (36 sessions) infers open loop from the recording name.
2. **The 5-fold open-loop `gaussian_2d` fit was never redone on `ast_neuropil=False` traces.**
   In `fit_gaussian_blob.fit_rs_of_tuning`, a `k_folds > 1` fit only ran closed loop, so the
   Oct 2025 refit left `rsof_test_rsq_openloop_actual_g2d` (the selection criterion of
   Fig. 2h–j) on Sep 2024 neuropil-on fits for 35 sessions; `S20230615` had none.
3. **Three sessions still carried 2024 neuropil-on fits in `neurons_df.pickle`:**
   `PZAH10.2f_S20230908` and `PZAG3.4f_S20220504` (RS/OF, depth tuning and dF/F RF), and
   `PZAG3.4f_S20220503` (closed-loop 5-fold `g2d` only).
4. **Sessions synced one monitor frame early.** Recordings whose `FrameLog.csv` starts at
   `FrameIndex = 1` had been synced by row before the fix `9083052` (15 Nov). All jobs since
   27 Nov use FrameIndex matching (`ROW_MATCHED_PROJECTS` is empty on `main`), so 13 sessions
   were refit for consistency (decided 28 Nov).

## 2. What was done

| Step | Result |
| :--- | :--- |
| Flexilims fix (27 Nov) | `protocol = "SpheresPermTubeRewardPlayback"` set online on the two recordings; 36 open-loop sessions (7 five-depth, 29 eight-depth). The change does not affect sync, fits or decoding, which identify recordings by name. |
| RS/OF refits (27–28 Nov) | 38 sessions on NEMO: 5-fold open-loop `g2d` for 35 sessions, all RS/OF models for `S20230908` and `S20220504`, closed-loop 5-fold `g2d` for `S20220503`. Single 8-CPU jobs were 10–100× too slow (BLAS oversubscription) and were replaced by ROI-batch arrays (`fit_rsof_array`, 1 thread), verified bit-identical on `S20230606`. |
| Depth + dF/F RF refit | `S20230908` (28 Nov 08:00) and `S20220504` (28 Nov 21:11, 11.5 h). The first `S20220504` job crashed in `iterate_fit` (one `curve_fit` restart not converging, ROI 679, stationary trials); fixed in `cottage_analysis` `201324a`. |
| FrameIndex resync (28 Nov) | 13 sessions refit in full (RS/OF, depth, dF/F RF, spike RF): `PZAH10.2d_S20230613`, `S20230628`, `S20230703`; `PZAH10.2f_S20230609`, `S20230615`, `S20230623`, `S20230627`, `S20230912`; `PZAH8.2f_S20230214`, `S20230313`; `PZAH8.2h_S20230202`, `S20230224`, `S20230303`. Spike RF also redone for `S20230908`. Flexilims trial counts unchanged for all. |
| Copy to BlackPasspo | 42 sessions (`neurons_df.pickle`, 14 `neurons_df_spks.pickle`, new fit files); sizes equal to NEMO; verification passed for all. |
| Offline database | `offline_database.json` refreshed 28 Nov: 36 open-loop / 84 sessions. |
| Caches | Per-session `psth_crossval.pkl` (15 sessions) and `rs_stats.pkl` (14) recomputed. All pooled caches rebuilt 29 Nov (~10 h on the laptop). The decoder table was built on NEMO: the per-session `decoder_results.pickle` total 110 GB and the `main` notebook cell of the time loaded them whole. |
| Figures and stats | Full pipeline 29 Nov, all notebooks succeeded. 299 macros, 58 changed, none added or removed; no p-value crosses 0.05. Committed as `d14e32a`; regenerated identically after the release sync (`22285a0`). |

Main numbers: open-loop sessions 34 → 36 and neurons 22,851 → 23,921; Fig. 2 open-loop
neurons 3,961 → 4,270 of 9,462 → 9,824; decoder error difference 0.31 → 0.34 (p 0.0021 →
0.0017); Fig. 1 depth-selective neurons 27,127 → 27,022 (45.3 % → 45.1 %). Fig. 3, S1, S2, S4
and S7 are unchanged.

Code changes: `cottage_analysis` `fe4bc29` (pipeline fits and merges the 5-fold open-loop
`g2d`, excludes `no_acc` files from merges), `201324a` (`iterate_fit`), `de77258` (Fig. 1J
histogram axis); `v1_depth_map` `d14e32a`, `bdf69ce` (Fig. 1J).

## 3. Where things are

- **NEMO job folders** (`/nemo/lab/znamenskiyp/home/users/blota/slurm_jobs/`):
  `openloop_rsof_refit_20261127/`, `depth_rf_refit_20261127/`, `index_sync_refit_20261128/`,
  `decoder_caches_36sessions_20261128/`.
- **Backups, NEMO session folders:** `neurons_df.pickle.bak_20261127_pre_ol_k5` (38 sessions),
  `*.bak_20261128_pre_index_sync` and `fits_row_sync_backup_20261128/` (13 sessions),
  `psth_crossval.pkl.bak_pre_refit`, `rs_stats.pkl.bak_pre_refit`.
- **Backups, BlackPasspo session folders:** `neurons_df.pickle.bak_20261127` (38 sessions),
  `*.bak_20261128_pre_index_sync`, `psth_crossval.pkl.bak_pre_refit`, `rs_stats.pkl.bak_pre_refit`.
- **Backups, figure caches:** `*.bak_pre_refit` and `*.bak_34sessions` in the analysis root
  (`/Volumes/BlackPasspo/v1_depth_map/analysis/`); on NEMO `*.bak_20261129_pre_refresh`.
- **Rollback:** restore those backups, set the two recordings back to `SpheresPermTubeReward`
  online, re-download the offline database, rebuild the caches and rerun the pipeline.
  `offline_database.json.bak_20261115` is a 14 Nov snapshot (the 15 Nov one was overwritten).

## 4. Things learned

- The depth fit is not bit-reproducible: unaffected sessions change by ~1e-5 and a minority of
  poorly constrained ROIs land in another optimum (Spearman of the cross-validated preferred
  depth old vs new 0.70–0.86). Depth-selective counts move by at most 3 per session.
- `depth_tuning_test_*_closedloop_notrunning` is filled only in the 15 refit sessions and NaN
  elsewhere. No figure reads these columns.
- Rebuilding all caches takes ~10 h locally (`figsupp5_rsof` and `figsupp9_v1_depth_map` ~3.8 h
  each). Cache writers must run before their readers; the current pipeline does this.
- The 17–18 Nov decoder rerun already used FrameIndex matching (fix `9083052` is an ancestor of
  the commit checked out on NEMO when those jobs started), so the decoder was not rerun.
- `neurons_df_spks.pickle` copies non-RF columns at build time, but notebooks only take its
  `rf_*` columns (`pipeline_utils.load_neurons_df`), so a stale copy there is harmless.
- Not investigated: the open-loop test R² does not track the single-fit R² in
  `PZAH10.2f_S20230609` (correlation ~0) and `PZAH8.2f_S20230313` (0.2).

## 5. Still to do

- [ ] Look at the regenerated figures. Checked so far: `fig2.svg`, `fig_openloop.svg`, Fig. 1J.
  Changed and not yet looked at: the rest of Fig. 1, Fig. 4, Fig. S3, S5, S6, S8, S9, S10.
- [ ] Copy `manuscript_stats.tex`, the changed panels and the Table S1 numbers to Overleaf (manual).
- [ ] Reword in the manuscript: "depth-selective neurons had direction preferences similar to those of
  other neurons" (panel F is now p = 0.0335; panel E still p = 0.92), and give the 1/3 cut-off in the
  Fig. S10 legend.
- [x] **Fig. S10 gratings chain with FrameIndex matching** (section 6): done 29 Nov, committed as `6381fde` with the panel F cut-off at 1/3 (`statRevGratDirP` = 0.0335).
- [ ] `release/paper`, data package, figshare, tag: `notes/10_sync_main_and_release_plan.md`, Phase 3.

## 6. Fig. S10 gratings chain with FrameIndex matching (decided and done 2026-11-29)

> **Outcome, 2026-11-29 20:10.** Production is now FrameIndex-matched on BlackPasspo and on NEMO.
> - Input check `65292510`: of 200 inputs, only the Fig. 2 table and four `neurons_df.pickle`
>   differ from 20 Nov (`PZAH10.2f_S20230912`, refit; `PZAH10.2d_S20230920`, `S20230922`,
>   `PZAH10.2f_S20230924`, which received the 5-fold open-loop columns). No raw input, trace,
>   frame log or `iscell` file changed.
> - Cell table rerun `65292511` → `results/cache_gratings_20261129/` (1 min).
> - Replaced: the six `neurons_df_sftf.pickle` / `.json`, `grating_tuning_cells.csv`, the slim
>   and trial caches, `running_models/` (merged fits, `frames/`, `frames_slow/`). Kept:
>   `lag_sweep/`, `neurons_df_sftf_spks.*`. Old files: BlackPasspo
>   `/Volumes/BlackPasspo/agent_cache/sftf_regen_frameindex_202611/production_row_matched_backup_20261129/`,
>   NEMO `sftf_regen_frameindex_202611/production_row_matched_backup_20261129/` (job `65292538`).
> - `figsupp10_gratings` rerun with `RELOAD = True` (5 min); the two rebuilt caches were copied
>   back to NEMO. Table S1 SF/TF row unchanged.
> - Cells, row-matched → FrameIndex: SF/TF tuned 1,442 → 1,429 (19 gained, 32 lost);
>   responsive 1,552 → 1,556; orientation selective 775 → 780; direction selective 386 → 385;
>   RS/OF tuned 501 → 506 (threshold). Fit parameters correlate at 0.93–0.998 (Spearman).
> - Stats: 299 macros, **35 `statRevGrat*` changed**. **One p-value crosses 0.05:**
>   `statRevGratDirP` 0.0561 → 0.0229 (direction-tuned cells, 130 → 132 vs 393 → 389). The Holm
>   corrected ones stay below 0.05 (`SpeedDepthPHolm` 0.0276 → 0.0324, `SfDepthPHolm` 0.0291 →
>   0.0324). `statRevGratSfShiftDepthMedian` now prints as `-0.00`.
> - **Panel F cut-off changed to 1/3 (29 Nov, evening).** The direction comparison was found
>   fragile: at 0.3 the χ² p moved from 0.056 to 0.023 with the switch, it is below 0.05 only
>   for cut-offs of ~0.20–0.35 and for 8 bins (4, 6, 12 bins: 0.08–0.27), and it vanishes with
>   the model-free `dir_selective` selection (94 / 291 cells, p = 0.96). A within-session
>   permutation gives the same p as the χ². `DSI_THR = 1 / 3` (preferred response at least
>   twice the null) gives 120 / 359 cells and p = 0.0335, the same with row matching (0.034).
>   The difference is an excess of depth-selective cells at ~315–330° (forward and down) and an
>   excess of other cells at 180°. Exploratory figure:
>   `/Volumes/BlackPasspo/agent_cache/figsupp10_panelF_bins/figsupp10F_bins.png`.
> - Committed as `6381fde` (FrameIndex chain + cut-off 1/3). The manuscript sentence "depth-selective
>   neurons had direction preferences similar to those of other neurons" needs rewording.


**Decision:** adopt the FrameIndex regeneration of the gratings chain that already exists on
NEMO. This reverses the 20 Nov decision to keep the gratings row-matched.

**Why.**
- The six grating sessions are affected (found 19 Nov, not re-measured since): the fix moves
  some grating onsets by one imaging volume, 15–22 % of trials change length by one volume, and
  a few cells change selection flags. Sessions: `PZAH10.2d_S20230920`, `PZAH10.2d_S20230922`,
  `PZAH10.2f_S20230817`, `PZAH10.2f_S20230912`, `PZAH10.2f_S20230914`, `PZAH10.2f_S20230924`.
- With the 13 sessions refit and the release switching to FrameIndex matching, Fig. S10 would
  be the only figure still computed with row matching.
- The whole production chain is row-matched: trial tables, `neurons_df_sftf.pickle` (15 Oct),
  `running_models/` including `frames/` and `frames_slow/` (28 Oct, on BlackPasspo and on
  NEMO) and `grating_tuning_cells.csv` (18 Nov) all predate or ignore the fix. (An earlier
  version of this note said the frames postdated the fix; the file dates show they do not.)
- A normal run does not show this: `figsupp10_gratings.ipynb` reads
  `<analysis>/cache_gratings/` with `RELOAD = False`. A rebuild on `main` would re-sync with
  FrameIndex matching and change the numbers.
- `PZAH10.2f_S20230912` is both a grating session and one of the 13 refit sessions: its depth
  and RS/OF columns in `cache_gratings/` were copied before the refit. The RS/OF threshold is
  applied at run time and is current (501 → 506 RS/OF cells in `d14e32a`).

**What exists.** NEMO run dir
`/nemo/lab/znamenskiyp/home/users/blota/sftf_regen_frameindex_202611/` (`JOBS.txt`,
`CODE_VERSION.txt`, `PATCHES.diff`; `cottage_analysis` `516df73`, `v1_depth_map` `c053c1b`,
with patched run-dir copies of `rerun_depth_sftf.py` and `sftf_grating_cells.py`). Jobs
`64514115`–`64514120` completed 19–20 Nov. `results/` (4.0 GB), nothing written to production:
- `neurons_df_sftf/<session>/`: trial-level fits.
- `running_models/`: `frames/`, `frames_slow/`, 3,012 per-ROI fits and the six merged
  `*_sftf_running_models.pickle` / `.json` (20 Nov), fitted as on `main`: dF/F, lag 0, skip 8,
  models `base gain gain_tf gain_sf rsg rsg_tf rsg_sf`.
- `cache_gratings/`: `grating_tuning_cells.csv` and `cache/*_neurons_slim.pickle`,
  `*_sftf_trials.pickle` only. It has **no** `speed_curves_v9.pickle`, no depth example and no
  `lag_sweep/`.

**Which step reads what** (checked in the code, 29 Nov):
- The trial-level fit (`rerun_depth_sftf.py` → `cottage_analysis/pipelines/depth_SFTF.py`) uses
  `create_neurons_ds` only to find the session folder; it syncs the SFTF recordings itself.
- The frame-level models (`sftf_running_models.py`) read `plane0/iscell.npy` and
  `neurons_df_sftf.pickle`, and fit only the cells that are SF/TF tuned there.
- Only `sftf_grating_cells.py` reads `neurons_df.pickle` (for `*_neurons_slim.pickle` and
  `grating_tuning_cells.csv`) and the Fig. 2 threshold.

So the refit of `PZAH10.2f_S20230912` only requires rerunning `sftf_grating_cells.py`, and the
merged frame-level models can be taken from the regeneration as they are: they come from the
same FrameIndex `neurons_df_sftf.pickle`, which is what the notebook's left merge with
`speed_curve_cells` needs (cells newly SF/TF tuned would otherwise get NaN slopes).

**Procedure.**
- [x] Check the run is still valid: `results/input_check_after.tsv` vs `input_check_before.tsv`,
  and that no input of the six sessions changed since 19 Nov other than the refit of
  `PZAH10.2f_S20230912` and the Fig. 2 table (`fig2/results_all_rsof_closedloop.parquet` on
  NEMO was refreshed on 29 Nov, so its checksum is expected to differ).
- [x] Rerun only `sftf_grating_cells.py` on NEMO (run-dir copy, `--rebuild`, into a new output
  folder), so that `grating_tuning_cells.csv` and the `*_neurons_slim.pickle` take the refit
  depth and RS/OF columns of `S20230912` and the current Fig. 2 threshold. No trial-level or
  frame-level refit is needed. Checked in `PATCHES.diff` and `sftf_grating_cells.sbatch`
  (29 Nov): the job runs `src/v1_depth_map/precompute_data/sftf_grating_cells.py --rebuild
  --out-dir results/cache_gratings --sftf-dir results/neurons_df_sftf` with `PYTHONPATH` on the
  run dir's `src/` (`v1_depth_map` `c053c1b`, `cottage_analysis` `516df73`). So it reads the
  regenerated `neurons_df_sftf`, not production, and its old `paths.py` resolves the Fig. 2
  table to `v1_manuscript_figures/ver_rev1/fig2/results_all_rsof_closedloop.parquet`, the file
  refreshed on 29 Nov. **Change `--out-dir` to a new folder** (e.g. `results/cache_gratings_20261129`)
  so the 19 Nov output is kept for comparison.
- [x] Copy `results/` to `/Volumes/BlackPasspo/agent_cache/sftf_regen_frameindex_202611/` and
  compare old vs new: trial counts and lengths, selected cells, Fig. S10 statistics.
- [x] Back up, then replace on BlackPasspo and NEMO, **file by file, not the folder wholesale**:
  - the six `neurons_df_sftf.pickle` / `.json` in the session folders;
  - in `cache_gratings/`: `grating_tuning_cells.csv`, `cache/*_neurons_slim.pickle`,
    `cache/*_sftf_trials.pickle`, `running_models/` (merged fits, `frames/`, `frames_slow/`);
  - **delete** `cache/speed_curves_v9.pickle` and
    `cache/PZAH10.2d_S20230922_roi558_depth_example.pickle` so they are rebuilt;
  - **keep** `cache_gratings/lag_sweep/` (29 Oct): the regeneration does not have it and
    `revisions/rf_spike_tau/lag_choice.ipynb` and the lag-sweep scripts read it.
  - `neurons_df_sftf_spks.pickle` (12 Oct, all six sessions) is left untouched: no manuscript
    figure, `sftf_grating_cells.py`, `build_methods_dataset_tables.py` or `release/paper`
    notebook reads it (only `revisions/sftf/sftf_plots.py` and `sftf_running_models.py --trace
    spks`). It stays row-matched and is excluded from the release package.
- [x] Rerun `figsupp10_gratings.ipynb` **with `RELOAD = True`** (rebuilds the depth example and
  the held-out speed curves; with `RELOAD = False` a leftover `speed_curves_v9.pickle` would
  either fail the `heldout_counts` assertion or draw stale panels M–P), then the stats build
  and tests, and `methods_dataset_tables.ipynb` (SF/TF row of Table S1). The `statRevGrat*`
  macros will change by an amount not yet measured; review before committing.
- [x] Copy the two caches rebuilt locally by the notebook (`cache/speed_curves_v9.pickle`,
  `cache/PZAH10.2d_S20230922_roi558_depth_example.pickle`) back to the NEMO `cache_gratings/`,
  so NEMO is not left without them. Not needed if the release package's `analysis/` is
  assembled from BlackPasspo (`analysis_release`), where the release run rebuilds them.
- [x] Record the outcome here and in `notes/10_sync_main_and_release_plan.md` (the release run
  and the data package must use the new files).

**Not decided:** whether the NEMO run dir is deleted afterwards.

## 7. Optional metadata hygiene (not done)

Three other recordings have a Flexilims `protocol` that disagrees with their name; none affects
any figure: `PZAH8.2i_S20230220` `R173257` and `R183541` (playback tagged
`SpheresPermTubeReward`; the session has another correctly tagged playback),
`PZAH8.2f_S20230210_R181229` (tagged `Fourier`; session excluded, missing photodiode) and
`PZAH10.2f_S20230626_R174919_Fourier` (tagged playback; session excluded, not V1).
