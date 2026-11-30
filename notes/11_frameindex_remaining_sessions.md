# FrameIndex matching: sessions still row-matched (found 2026-11-29)

**Status:** option 1 chosen 2026-11-29 (narrowed scope), refit started (section 7).
Original status: open, decision needed. Found while preparing the commit that switches
`release/paper` to FrameIndex matching (`notes/10_sync_main_and_release_plan.md`, Phase 3).
That commit and the README rewrite are on hold until this is settled.

## 1. Summary

Two sessions of the revision project that are used in the figures have a sphere-protocol
recording whose `FrameLog.csv` starts at `FrameIndex = 1`, and their shipped fits predate the
fix (`cottage_analysis` `9083052`, 15 Nov). They were not part of the 28 Nov refit, which only
covered the main dataset.

| Session | Tag in `revision_sessions.py` | Offset recording | Fits |
| :--- | :--- | :--- | :--- |
| `PZAH17.1e_S20250313` | `multidepth` | `R171518_SpheresPermTubeReward` (the multi-depth recording `R161309_SpheresPermTubeReward_multidepth` starts at 0) | `neurons_df.pickle`: depth fit of Feb 2026 (file rewritten 17 Nov by the stale-Spearman fix only); `neurons_df_spks.pickle`: RF fit of 5 Oct (rewritten 17 Nov likewise) |
| `PZAG16.3b_S20250226` | `spheretube_3` (multi-day) | `R161639_SpheresPermTubeReward` | `neurons_df.pickle` of 10 Feb 2026; `neurons_df_spks.pickle` of 5 Oct |

Consequences if nothing is done:
- The planned README sentence "every result uses FrameIndex matching" would be false for
  these two sessions.
- Once `release/paper` stops forcing row matching (`v1_depth_map/__init__.py`), any step that
  re-syncs them is one monitor frame (7 ms) away from their shipped fits. On `main` this is
  already the case since 27 Nov.

## 2. What was scanned

Every `*FrameLog.csv` under `/Volumes/BlackPasspo/v1_depth_map/raw/` (274 files, both
projects), reading the `FrameIndex` of the first row.

| Project | First `FrameIndex` = 0 | = 1 | > 1 | no `FrameIndex` column |
| :--- | :---: | :---: | :---: | :---: |
| `hey2_3d-vision_foodres_20220101` | 139 | 59 | 0 | 32 |
| `colasa_3d-vision_revisions` | 38 | 3 | 3 | 0 |

The 32 recordings without the column are 2022 recordings (`PZAG3.4f`, `PZAH6.4b`); row
matching is the only option for them, so they are not affected.

Recordings that do not start at 0, by what they feed:

| Group | Sessions | State |
| :--- | :--- | :--- |
| Sphere protocol, main dataset, in the 84 figure sessions | 14: `PZAH10.2d_S20230613`, `S20230628`, `S20230703`; `PZAH10.2f_S20230609`, `S20230615`, `S20230623`, `S20230627`, `S20230908`, `S20230912`; `PZAH8.2f_S20230214`, `S20230313`; `PZAH8.2h_S20230202`, `S20230224`, `S20230303` | all refit 28 Nov (`notes/09`) |
| Gratings (SFTF), 27 recordings | the six grating sessions | switched 29 Nov (`notes/09`, section 6) |
| Treadmill (`SpheresTubeMotor`), revision project | `PZAG16.3c_S20250401` (first index 1); `PZAG22.1a_S20260317`, `PZAG22.1b_S20260303` (242, 257); `PZAG22.1b_S20260303b` (250, excluded, not V1) | `PZAG16.3c_S20250401`: FrameIndex-matched according to the current release README; PZAG22: refit 15 Nov. **Not re-verified on 29 Nov.** |
| Sphere protocol, main dataset, not used by any figure | `PZAH10.2d_S20230728`, `PZAH8.2h_S20230314`; excluded: `PZAH10.2f_S20230911`, `PZAH8.2f_S20230213` (missing photodiode), `PZAH8.2h_S20230310` (too few trials) | no action |
| Size control (Fig. S4) | none: the logs of `PZAH10.2d_S20230822`, `PZAH10.2f_S20230815`, `PZAH10.2f_S20230907` start at 0 | no action |
| "Fourier" recordings, main dataset | 10 recordings in 7 sessions (`PZAH10.2f_S20230601`, `PZAH8.2f_S20230313`, `S20230323`, `PZAH8.2h_S20230302`, `S20230303`, `PZAH8.2i_S20230330`, `S20230404`) | no action (zero references in `v1_depth_map/figures/` or `figure_utils/`, verified 29 Nov) |
| **Sphere protocol, revision project, used in figures** | **`PZAH17.1e_S20250313`, `PZAG16.3b_S20250226`** | **row-matched, not refit** |

## 3. Where the two sessions are used (verified in code, 29 Nov)

- `PZAH17.1e_S20250313` (`multidepth`): enters both `figure4_receptive_fields.ipynb` and
  `figsupp8_multidepth_receptive_fields.ipynb` (via the `multidepth` tag in
  `revision_sessions.py`).
  - From `neurons_df.pickle` (affected recording `R171518_SpheresPermTubeReward`):
    `depth_tuning_test_spearmanr_*_closedloop` and `preferred_depth_closedloop` (used in
    Fig. 4E to select `depth_neurons` and correlate preferred depth against multi-depth RF peak
    depth).
  - From `neurons_df_spks.pickle` (`RF_FILE`): `rf_coef_closedloop`,
    `rf_coef_ipsi_closedloop`, and `rf_preferred_depth_closedloop` (affected recording; used in
    Fig. S8 for the single-depth vs multi-depth RF correlation and peak-depth comparison).
  - The `rf_*_closedloop_multidepth` columns come from `R161309_SpheresPermTubeReward_multidepth`
    (`FrameIndex = 0`) and are unaffected. Neither RS/OF nor dF/F RF columns are used. The mouse
    has a second multi-depth session, `PZAH17.1e_S20250318`, which is unaffected.
- `PZAG16.3b_S20250226` (`spheretube_3`): enters the multi-day panels of Fig. 1 (N–P;
  `figure1_depth_selectivity.ipynb` includes all four mice's `spheretube_*` sessions and only
  drops `PZAH17.1e` Day 1 — `PZAG16.3b_S20250401` is only the excluded treadmill session) and
  the multi-day row of Table S1 (`build_methods_dataset_tables.py`).
  - From `neurons_df.pickle`: only `depth_tuning_test_spearmanr_*_closedloop` and
    `preferred_depth_closedloop` are read. No RS/OF or RF columns are used by any manuscript
    figure.

## 4. Options

1. **Refit the two sessions with FrameIndex matching** (recommended; consistent with the rest,
   and much smaller than a full session refit):
   - On NEMO, refit only the columns actually used:
     - `PZAG16.3b_S20250226`: depth fit only via
       `precompute_data/refit_closedloop_depth.py PZAG16.3b_S20250226 --out-dir DIR` then
       `--merge` (the script hard-codes `PROJECT = "colasa_3d-vision_revisions"` and
       `FILTER_ROIS = {"anatomical_only": 3, "annotated": True}`).
     - `PZAH17.1e_S20250313`:
       1. Depth fit via `refit_closedloop_depth.py PZAH17.1e_S20250313 --out-dir DIR` then
          `--merge`.
       2. **Stale-Spearman check:** `find_depth_neurons.py` still skips all-NaN ROIs with
          `continue` (line 573), and `PZAH17.1e_S20250313` was one of the four sessions
          patched by hand on 17 Nov (6 rows). After `--merge`, verify that wherever
          `depth_tuning_test_rsq_closedloop*` is NaN, the corresponding Spearman `rval` and
          `pval` are also NaN (and zero/NaN them if not).
       3. Single-depth spike RF: **`rf_fit_spikes.py` does NOT update in place and has no
          `--out-dir` flag** — it reads `neurons_df.pickle`, fits the given protocols, and
          unconditionally overwrites `neurons_df_spks.pickle`. Running it with only
          `--protocols SpheresPermTubeReward` would replace the spike `rf_*_closedloop_multidepth`
          columns with the dF/F ones from `neurons_df.pickle`; running it with both protocols
          would refit the multi-depth RFs (which came from the special October rerun).
          **Required procedure:** back up `neurons_df_spks.pickle` first, run
          `rf_fit_spikes.py PZAH17.1e_S20250313 --project colasa_3d-vision_revisions --annotated --protocols SpheresPermTubeReward`
          (or a small copy writing to a separate output), then **merge only the single-depth
          `rf_*_closedloop` columns** (excluding `*_multidepth`) into the backed-up
          `neurons_df_spks.pickle`. Also check that `spheres.sync_all_recordings` with
          `protocol_base="SpheresPermTubeReward"` does not pull in the `_multidepth` recording.
     - No RS/OF or dF/F RF fits are needed for either session.
   - Back up first, as for the 13 sessions; copy to BlackPasspo; rerun Fig. 1 (the multi-day
     panels read `neurons_df.pickle` directly at run time, no multi-day cache), Fig. 4, and
     Fig. S8 (and rebuild the RF caches that include `PZAH17.1e_S20250313`), then the stats.
   - Expect small changes, as for the 13 sessions: depth-fit parameters at ~1e-5 for most
     ROIs with a minority moving to another optimum; in Fig. S8, single-depth spike RF also
     determines `rf_sig`, so RF / significant-RF neuron counts can shift slightly in addition
     to the correlation and peak-depth comparison.
   - **README caveat:** with this narrowed scope, the unused dF/F RF and RS/OF columns of
     these two sessions remain row-matched in the shipped `neurons_df.pickle`. State this in
     the README (e.g., *"for `PZAH17.1e_S20250313` and `PZAG16.3b_S20250226`, columns not used
     by any figure were not refit"*), unless those columns are refit too.
2. **Keep them row-matched and name them in the README** as the exception. Nothing is
   recomputed; the release keeps a mixed state for two sessions, and the code would need the
   row matching for them only if they are ever re-synced.

## 5. Also to confirm before the release README is rewritten

- ~~The sync of `PZAG16.3c_S20250401` and of the PZAG22 treadmill sessions.~~ Checked 29 Nov
  against `notes/02_processing_fits.md` §6 and the file dates on BlackPasspo (not by
  re-running the sync):
  - **PZAG22 (8 sessions):** all sync-dependent fits were redone with the fixed sync on
    15 Nov and merged (RS/OF sphere, per-frame and trial-average treadmill; closed-loop depth of
    `S20260128`; treadmill depth; RFs). Exception, already documented: the `_running` /
    `_notrunning` treadmill depth columns keep their old values. Only `PZAG22.1a_S20260128` is
    used by the figures (Fig. 3).
  - **`PZAG16.3c_S20250401`** (offset of 1 frame in the treadmill recording only; its
    closed-loop recording starts at 0): **mixed.** The trial-average plateau RS/OF fits
    (`*_treadmill_trial_average_legacy_plateau`, 11 configurations) were refit on 16 Nov, after
    the fix, and are the ones Fig. 3 and Fig. S7 use. Still row-matched: the per-frame
    treadmill RS/OF fits (`fit_rs_of_tuning_*_treadmill.pickle`, 23 Aug) and the treadmill
    depth fits (6 Nov, merged 14 Nov). `notes/02` records that no panel or statistic uses
    treadmill depth selectivity. **Same README caveat as for the two sessions above:** columns
    not used by any figure were not refit.
- **Prefix question of step 3, checked 29 Nov:** `protocol_base="SpheresPermTubeReward"` does
  not pull in the multi-depth recording. `spheres.sync_all_recordings` drops recordings whose
  name contains `multidepth` when the base is exactly `SpheresPermTubeReward` (special case,
  present in the pinned `de77258`), `regenerate_frames_all_recordings` does the same through
  `is_multidepth=False`, and the third selection excludes them explicitly. With the offline
  database, `PZAH17.1e_S20250313` selects only `R171518_SpheresPermTubeReward`, and
  `PZAG16.3b_S20250226` its single recording.
- ~~That no figure uses the "Fourier" recordings with an offset log.~~ Confirmed 29 Nov: zero
  references in `v1_depth_map/figures/` or `figure_utils/`.
- The 20 Nov README also lists, as computed with FrameIndex matching, "the depth decoders of
  13 original sessions": with the 28 Nov refit these are now consistent with their sessions.

## 6. State of the release branch when this was written

`release/paper` worktree (`/Users/blota/Documents/code/v1_depth_map_release`), clean, 7 commits
ahead of `origin/release/paper`: `9b65629` (pin `cottage_analysis` `de77258`), `32f16cf`,
`7c22d1e`, `58c3260`, `ef6da31`, `f15b9c2` (analysis commits from `main`), `d5b55e2` (Fig. S10
cut-off 1/3). Not done: FrameIndex switch in `__init__.py`, README rewrite, pipeline run,
regenerated stats, package, figshare, tag.

## 7. Execution log (option 1)

**2026-11-29 22:51, fits submitted on NEMO.** Run dir
`/nemo/lab/znamenskiyp/home/users/blota/slurm_jobs/revision_frameindex_refit_20261129/`
(`src/` on `PYTHONPATH`: `cottage_analysis` = `git archive` of `201324a`, `v1_depth_map` = the
`.py` files of local `main` at `4cc611e`; `CODE_VERSION.txt`, `JOBS.txt`, `logs/`, `results/`).
Each job asserts that `ROW_MATCHED_PROJECTS` is empty. None of them writes to a session folder.

| Job | What | Output |
| :--- | :--- | :--- |
| `65308873` | `refit_closedloop_depth.py PZAG16.3b_S20250226` | `results/PZAG16.3b_S20250226/closedloop_depth_fit.pickle` |
| `65308874` | `refit_closedloop_depth.py PZAH17.1e_S20250313` | `results/PZAH17.1e_S20250313/closedloop_depth_fit.pickle` |
| `65308875` | `rf_spikes_singledepth.py PZAH17.1e_S20250313` (run-dir script: same calls as `rf_fit_spikes.py --annotated --protocols SpheresPermTubeReward`, writing only the non-multidepth `rf_*` columns to a separate file) | `results/PZAH17.1e_S20250313/rf_spks_singledepth.pickle` |

Next: check the results; merge with backups (`refit_closedloop_depth.py --merge` for the depth
columns, a column-wise merge of the single-depth `rf_*` columns into `neurons_df_spks.pickle`);
stale-Spearman check on `PZAH17.1e_S20250313`; copy to BlackPasspo; rerun Fig. 1, Fig. 4,
Fig. S8 and the RF caches; stats.

**2026-11-29 23:01, background refits of the columns no figure uses** (requested so that the
README caveat can be dropped later; not blocking the release work). Same run dir; every job
writes to `results/` only, nothing is merged.

| Job | What | Output in `results/<session>/` |
| :--- | :--- | :--- |
| `65313949` | dF/F single-depth RF, `PZAH17.1e_S20250313` (`rf_singledepth.py ... dffs`) | `rf_dffs_singledepth.pickle` |
| `65313950` | dF/F RF, `PZAG16.3b_S20250226` | `rf_dffs_singledepth.pickle` |
| `65313952` | spike RF, `PZAG16.3b_S20250226` | `rf_spks_singledepth.pickle` |
| `65313955` (array 0–4, `manifest_rsof.txt`) | RS/OF with `refit_rsof_batched.py`, 11 configurations each: `sphere` for `PZAH17.1e_S20250313` and `PZAG16.3b_S20250226`; for `PZAG16.3c_S20250401` `treadmill_frames` (plateau and model) and trial-average `treadmill` (model). Each prepare task submits its own fit array and merge job. | `fit_rs_of_tuning_*.pickle` |
| `65313956` (array 0–1, `manifest_tmdepth.txt`) | treadmill depth, `PZAG16.3c_S20250401`, `plateau_single_frames` and `model_single_frames` | `treadmill_depth_fit*.pickle` |

**Not covered by any job, so still row-matched after these finish:**
- the `_running` / `_notrunning` **treadmill** depth columns of `PZAG16.3c_S20250401` and of the
  8 PZAG22 sessions: no script refits them (`refit_treadmill_depth.py` carries them over). For
  PZAG22 the old values are off by 1.7–2.8 s, not one frame. Options: add them to the refit
  script, or blank them;
- the spike (`_spks`) and other legacy variants of the treadmill RS/OF fits of
  `PZAG16.3c_S20250401` (reviewer analyses), if they are shipped;
- `neurons_df_sftf_spks.pickle` of the six grating sessions (not shipped);
- main-dataset sessions with an offset log that no figure uses (`PZAH10.2d_S20230728`,
  `PZAH8.2h_S20230314`, three excluded sessions), if they are shipped;
- the `no_acc` RS/OF fit files of the 14 main-dataset sessions (not checked whether they are
  shipped or when they were fit).

**2026-11-29 23:15, scope reduced on request:** only the plateau trial-average treadmill fits
are wanted. Cancelled: the per-frame treadmill RS/OF runs of `PZAG16.3c_S20250401` (plateau and
model; a first attempt had also collided in one work folder) and the model variant of its
treadmill depth refit. The trial-average *model* RS/OF fits had already finished; they are in
`results_not_merged/` and are not merged. The removal of the `_running` / `_notrunning`
treadmill depth columns was requested and then cancelled (43 files to rewrite per machine); those
columns are unchanged.

**2026-11-30, fits finished** (depth refits ended 01:26 and 01:51; no error, no convergence
warning). Old → new, one-sided Spearman selection on all ROIs:

| Session | Depth selective | running frames | Preferred depth old vs new (Spearman) | Spike RF coefficients old vs new (median per-ROI r) |
| :--- | :---: | :---: | :---: | :---: |
| `PZAG16.3b_S20250226` | 414 → 409 (1 gained, 6 lost) | 398 → 402 | 0.94 (cross-validated 0.85) | 0.993 |
| `PZAH17.1e_S20250313` | 146 → 153 (8 gained, 1 lost) | 147 → 149 | 0.87 (cross-validated 0.77) | 0.989 |

- As in the main dataset, `depth_tuning_test_*_closedloop_notrunning` was all NaN before and is
  now filled (17 and 10 ROIs selective on stationary frames).
- Stale-Spearman check on both sessions: 0 ROIs with a NaN test R² and a non-NaN Spearman, before
  and after.

**2026-11-30 07:35, merged on NEMO** (interactive job, backups, column-by-column verification),
then copied to BlackPasspo at 07:45 (local files were byte-identical to the NEMO pre-merge files;
md5 of the copies checked; local backups `*.pre_frameindex_fix_backup_20261130`):

| Session | Merged | NEMO backup |
| :--- | :--- | :--- |
| `PZAG16.3b_S20250226` | closed-loop depth (30 columns), closed-loop RS/OF (89 columns) into `neurons_df.pickle`; single-depth spike RF (9 columns) into `neurons_df_spks.pickle` | `neurons_df.pickle.pre_frameindex_fix_backup`, `neurons_df_spks.pickle.pre_frameindex_rf_spks_20261130` |
| `PZAH17.1e_S20250313` | closed-loop depth (32), closed-loop RS/OF (89), single-depth dF/F RF (9) into `neurons_df.pickle`; single-depth spike RF (9) into `neurons_df_spks.pickle`. The `*_multidepth` columns are untouched. | `neurons_df.pickle.pre_frameindex_fix_backup`, `.pre_frameindex_rf_dffs_20261130`, `neurons_df_spks.pickle.pre_frameindex_rf_spks_20261130` |
| `PZAG16.3c_S20250401` | treadmill depth, plateau (24 columns; the `_running_` / `_notrunning_` ones skipped) | `neurons_df.pickle.pre_frameindex_fix_backup` |

Only the nine columns that the RF fit writes were merged (`rf_coef`, `rf_rsq`, the ipsi pair,
the two regularisation columns, `rf_preferred_depth`, `rf_depth_popt`, `rf_depth_rsq`, all
`_closedloop`); `rf_azi` / `rf_ele` are carried over by the fit and were left alone. The copies
of the non-RF columns inside `neurons_df_spks.pickle` are not refreshed (never read:
`load_neurons_df` takes only `rf_*` from that file). Results, logs and `JOBS.txt` are also in
`/Volumes/BlackPasspo/agent_cache/revision_frameindex_refit_20261129/`.

**Found: the stored dF/F RF of `PZAG16.3b_S20250226` is not the current fit.** Its coefficients
correlate at 0.12 with the new dF/F fit and at 0.12 with the spike fit, their norm is 18 times
larger, `rf_rsq_closedloop` is NaN for every ROI and three columns of the current RF step are
missing. The new dF/F fit correlates at 0.73 with the spike fit. So the stored columns come
from an older RF fit, not from a 7 ms shift. No figure reads them (the manuscript uses the spike
RFs).

**2026-11-30 07:51, stale dF/F RF of `PZAG16.3b_S20250226` replaced** (user request): 9 columns
merged into `neurons_df.pickle` (6 replaced, 3 added: `rf_preferred_depth_closedloop`,
`rf_depth_popt_closedloop`, `rf_depth_rsq_closedloop`), verified; backups
`neurons_df.pickle.pre_frameindex_rf_dffs_20261130` on NEMO and BlackPasspo.

**2026-11-30 08:10, figures rerun on `main`:** Fig. 1, 3, 4, S7, S8, stats compiled, 29 tests
passed.
- **Fig. 4 failed at first** (`IndexError: index 2450 is out of bounds`). The refit, with the
  NaN-aware `best_depth` of the current `find_depth_neurons`, gives `best_depth = NaN` to the 6
  ROIs of `PZAH17.1e_S20250313` that have no trace (non-cells); the old file held a number
  there. The notebook built its depth list with `neurons_df.best_depth.unique()`, so NaN became
  a ninth "depth" and no stimulus frame had spheres at all nine. Fixed in
  `figure4_receptive_fields.ipynb`: `best_depth.dropna().unique()` (5 places). The same edit is
  needed on `release/paper`.
- **Stats: 299 macros, 5 changed, all in the third decimal:** `statFigOneMultidayPrefDepthR`
  0.819 → 0.818; `statSuppEightRFCorrMedianContra` 0.334 → 0.333; `statSuppEightPeakDepthR`
  0.561 → 0.560; `statSuppEightPeakDepthMedianRatio` 0.939 → 0.941;
  `statSuppEightPeakDepthRatioIQR` 0.669–1.506 → 0.669–1.493. No Fig. 3, Fig. 4 or Fig. S7 value
  changed.
- Staged on `main`, not committed: the Fig. 4 notebook and the regenerated stats.

**Still row-matched after all this** (for the README): the `_running` / `_notrunning`
treadmill depth columns of the treadmill sessions (`PZAG16.3c_S20250401`, 1 frame; the 8 PZAG22
sessions, 1.7–2.8 s), the per-frame and model-variant treadmill RS/OF fits of
`PZAG16.3c_S20250401`, and the spike variants used by reviewer notebooks. No manuscript figure
reads any of them.
