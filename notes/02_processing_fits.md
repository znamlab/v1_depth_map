# 02 - Processing & Model Fitting Tracking

This document tracks downstream computational processing — model fitting (depth tuning, receptive fields,
RS/OF integration, ridge decoders) and the state and lineage of `neurons_df`.

> [!NOTE]
> **All model fitting and processing is complete.** All single-session `neurons_df` files, receptive field models,
> RS/OF tuning fits, decoders, and controls are computed, verified, and saved to disk. There are no running or
> queued jobs on NEMO. This file serves as the reference for data lineage, column conventions, bounds, and backups.

---

## 1. Pipeline Overview & Data Lineage

```mermaid
flowchart TD
    A["2P Traces (ast_neuropil = False)"] --> B["cottage_analysis Processing Pipeline"]
    B --> C["Single-Session neurons_df.pickle"]
    C --> D1["RF Summary (rf_neurons_df_all.pkl)"]
    C --> D2["Decoder Summary (decoder_df_all.pickle)"]
    C --> D3["Motor Cut Parquets (ridge_decoder_*_motor_cut.parquet)"]
    C --> D4["Trial-Average Fits (run_trial_average_fits.py)"]
```

> [!IMPORTANT]
> **Data Lineage Requirement**: All model fits and `neurons_df` are computed with
> `filter_datasets={"anatomical_only": 3, "ast_neuropil": False}` to ensure consistency across figures and
> paper revisions.

---

## 2. Status & Outstanding Items

- **Model Fitting Status**: ✅ **100% Complete** across all sessions.
- **Figure Notebook Execution**:
  - [`figure3_depth_cells.ipynb`](../v1_depth_map/figures/figure3_depth_cells.ipynb): ✅ Re-executed with updated trial-average plateau g2d fits and elongation criteria (`fig_depth_cells.svg` generated).
  - [`figure_rsof_integration.ipynb`](../v1_depth_map/figures/figure_rsof_integration.ipynb): ✅ Re-executed with `_treadmill_trial_average_plateau` fits (`fig2.svg` and `fig2.pdf` generated).
  - [`figsupp_simulation_control.ipynb`](../v1_depth_map/figures/figsupp_simulation_control.ipynb): ✅ Updated to use plateau simulation data (`fig_supp_simulation_control.svg` generated).
- `presentations/` notebooks remain frozen reference artifacts reading historical column suffixes.
- Treadmill halves control (Fig 3 K-M) now covers the 4 current sessions: `PZAG22.1a_S20260128`
  fit on NEMO 2026-11-17 (array 64157708, cottage_analysis `23ef2ff`; `full` reproduces
  production, 1/461 ROIs differs, poor fit), results in
  `analysis/treadmill_halves/results/`. `fig_reviewer_treadmill_halves.ipynb` rerun: 109 cells
  kept in both halves, median axial |Δθ| 6.1° (84% within 22.5°; shuffled 31.3°).
- **Open (FrameIndex refit, §6):** adding `PZAG22.1a_S20260128` to Fig 3 raises the pooled
  empirical-null threshold of the trial-average g2d fit (its k5 test R² has a wide negative tail),
  so the 3 other sessions lose cells and the von Mises mixture of Fig 3M changes. Decide pooled vs
  per-session threshold.

---

## 3. Model Fitting Modules

| Fit Target | Pipeline / Script | Key Output File(s) | Uses ast:False |
| :--- | :--- | :--- | :---: |
| **Depth Selectivity** | `analyze_all_sessions.py` (`run_depth_fit=1`) | `neurons_df.pickle` | ✅ |
| **Receptive Field (RF)** | `submit_rf_only.py` / `analyze_all_sessions.py` | `rf_neurons_df_all.pkl`, `rf_all_sig.pkl` | ✅ |
| **RS / OF Integration** | `analyze_all_sessions.py` (`run_rsof_fit=1`) | `rsof_df.pickle`, `neurons_df.pickle` | ✅ |
| **Trial-Average Fits** | [run_trial_average_fits.py](../run_trial_average_fits.py) | Merged TA results | ✅ |
| **Full Cut Decoder** | [run_full_cut.py](../run_full_cut.py) | `ridge_decoder_neurons_motor_cut.parquet` | ✅ |
| **Grid Subsets Decoder** | [run_grid_subsets.py](../run_grid_subsets.py) | `ridge_decoder_subsets_*.parquet` | ✅ |
| **Size Control** | `size_control_all_sessions.py` | `neurons_df_size_control.pickle` | ✅ |
| **Drifting gratings (SF/TF)** | [`rerun_depth_sftf.py`](../v1_depth_map/precompute_data/rerun_depth_sftf.py), [`sftf_grating_cells.py`](../v1_depth_map/precompute_data/sftf_grating_cells.py), [`sftf_running_models.py`](../v1_depth_map/precompute_data/sftf_running_models.py) | `neurons_df_sftf.pickle`; `cache_gratings/grating_tuning_cells.csv`, `running_models/` | ✅ |
| **RS/OF Simulation Control** | [`fit_revision_simulation.py`](../v1_depth_map/precompute_data/fit_revision_simulation.py) | `simulated_responses_fit_{treadmill,spheres}_2_0.15_circular.parquet`, `simulated_responses_fit_treadmill_trial_average_plateau_2_0.15_circular.parquet` | N/A (sim) |

---

## 4. Merged Summary Datasets

The figure notebooks consume aggregated datasets under
`/Volumes/BlackPasspo/v1_depth_map/analysis/` (the analysis root of `paths.get_analysis_root()`;
until 2026-11-29 this folder was `processed/v1_manuscript_figures/ver_rev1/`):

| Dataset | File | Notes |
| :--- | :--- | :--- |
| **RF Neurons Summary** | `rf_neurons_df_all.pickle` | 14.3 GB (full-population RF params) |
| **Decoder Summary** | `decoder_df_all.pickle` | 497 KB |
| **RF Significant ROIs** | `rf_all_sig.pkl` | Significant depth/RF cells |
| **RF Gradient Bootstrap** | `rf_gradient_bootstraps.pkl` | Gradient bootstrap distributions |
| **Motor Cut Ridge Neurons** | `ridge_decoder_neurons_motor_cut.parquet` | Depth-orthogonal RS × OF target |
| **Motor Cut Predictions** | `ridge_decoder_predictions_motor_cut.parquet` | Cross-validated trial predictions |

---

## 5. Single-Session `neurons_df` Status

### Project: `colasa_3d-vision_revisions`

All sessions below have `neurons_df` from `ast_neuropil=False` traces, with depth, RF and RS/OF fits done.

| Mouse | Sessions |
| :--- | :--- |
| PZAG16.3b | `S20250224`, `S20250225`, `S20250226`, `S20250310`, `S20250313`, `S20250317`, `S20250401` |
| PZAG16.3c | `S20250219`, `S20250220`, `S20250221`, `S20250310`, `S20250313`, `S20250317`, `S20250401`\* |
| PZAG17.3a | `S20250227`, `S20250228`, `S20250303`, `S20250305`, `S20250306`, `S20250319`, `S20250402` |
| PZAH17.1e | `S20250304`, `S20250305`, `S20250306`, `S20250307`, `S20250311`, `S20250313`, `S20250318`, `S20250403` |

\* `PZAG16.3c_S20250401` has no RF fit (motor session).

The four **motor** sessions (`PZAG16.3b_S20250401`, `PZAG16.3c_S20250401`, `PZAG17.3a_S20250402`,
`PZAH17.1e_S20250403`) carry the `_treadmill*` columns.

> [!WARNING]
> `PZAG16.3b_S20250401` was **not in V1** (found 2026-11-14). It is flagged on flexilims
> (`exclude_reason = "not V1"`) and listed in `revisions/revision_sessions.EXCLUDED_SESSIONS`;
> `load_treadmill_population_neurons_df`, the trial-average/decoder session lists and the methods
> dataset table skip it. Its fits stay on disk but no treadmill analysis may use it. With
> `PZAG22.1a_S20260128` added as a `motor` session (2026-11-15, after the FrameIndex refit, §6),
> the treadmill population of Fig 3 is 4 sessions, 4 mice.

### Project: `hey2_3d-vision_foodres_20220101` (size control)

`PZAH10.2d_S20230822`, `PZAH10.2f_S20230815`, `PZAH10.2f_S20230907` — all present, all from ast:False traces.

---

## 6. Treadmill Column Conventions & Fit Bounds

### Column Naming Convention

Depth tuning reduces each trial to its trial-mean dF/F (no per-frame/trial-average axis). RS/OF has both axes.
The onset-detection method is always explicit, except bare `_treadmill` which denotes the plateau family:

| Suffix | Depth | RS/OF |
| :--- | :--- | :--- |
| `_treadmill` | plateau | per-frame, plateau |
| `_treadmill_plateau` | plateau (identical twin of `_treadmill`) | — |
| `_treadmill_model` | model | per-frame, model |
| `_treadmill_trial_average_plateau` | — | trial-average, plateau ← **what the figures read** |
| `_treadmill_trial_average_model` | — | trial-average, model |

> [!IMPORTANT]
> Invariant: no treadmill family may mix onset methods, and a suffix means the same thing in every session.
> Enforced by [`revisions/migrate_treadmill_columns.py --check`](../v1_depth_map/revisions/migrate_treadmill_columns.py).
> All four sessions pass this check.

Depth-tuned neuron yields (`is_depth_neuron_treadmill`, old seed → fixed seed; `_treadmill_model` in brackets):
- `PZAG16.3b_S20250401`: 185 → 286 (248 → 289)
- `PZAG16.3c_S20250401`: 227 → 335 (333 → 340)
- `PZAG17.3a_S20250402`: 152 → 322 (288 → 330)
- `PZAH17.1e_S20250403`: 200 → 202 (170 → 214)

> [!NOTE]
> 2026-11-14: the treadmill depth fits (`_treadmill`, `_treadmill_plateau`, `_treadmill_model`) in
> `neurons_df.pickle` are the fixed-seed refit (cottage_analysis f6d95de: NaN-aware `best_depth`,
> multi-start `fit_preferred_depth`; NEMO job 63283704, `analysis/treadmill_depth_refit/`), merged with
> [merge_treadmill_depth_refit.py](../v1_depth_map/precompute_data/merge_treadmill_depth_refit.py) on
> BlackPasspo and on NEMO. The old seed (first NaN depth) left 48–79% of plateau fits flat. Only the
> all-trials, `_crossval` and 5-fold test columns were merged: the `_running_treadmill*` /
> `_notrunning_treadmill*` depth columns, where present, are still old-seed fits.

### RS/OF Fit Bounds (`param_range`)

To prevent the Gaussian fit from degenerating into an unconstrained monotonic ramp on the motorized wheel,
tightened bounds tailored to the sampled stimulus grid (padded by one minimum sigma, factor $e^{0.5} \approx 1.6487$)
are enforced for the trial-average `treadmill` target:

| Parameter | Bound | Derivation |
| :--- | ---: | :--- |
| `rs_min` (m/s) | 0.023124 | 0.038125 / $e^{0.5}$ |
| `rs_max` (m/s) | 1.005720 | 0.61 × $e^{0.5}$ |
| `of_min` (°/s) | 0.606531 | 1 / $e^{0.5}$ |
| `of_max` (°/s) | 1688.291 | 1024 × $e^{0.5}$ |

The free-running sphere protocol and per-frame treadmill fits retain the standard wide bounds.

**2026-11-16 refit of the three 2025 sessions.** `PZAG16.3c_S20250401`, `PZAG17.3a_S20250402` and
`PZAH17.1e_S20250403` still had `_treadmill_trial_average_plateau` fits on the wide default bounds
(RS 0.5-500 cm/s, OF 0.03-3000 deg/s; e.g. `PZAG17.3a` ROI 249 pinned at 3000 deg/s), because the
Aug 28 refit predated `TREADMILL_PARAM_RANGE` (`ffaa88f`). All 11 configs were refit with
`fit_revision_treadmill.py --only treadmill --method plateau --use-col dffs --redo` and merged
with `--conflicts overwrite`; non-target columns untouched, median g2d `test_rsq` unchanged
(within 0.001), ROIs pinned on a bound now 45-60% (as in `PZAG22.1*`). Fig 3, Fig S7 and the
simulations were rerun on the new fits. The figure looked fine before only because
`treadmill_examples.py` clips scatter points to the axis limits.

**Provenance files.** Each run now writes `param_range_<target>_<method>_<use_col>.json` after a
pickle is saved, mapping every pickle to the bounds of the run that wrote it. The older
`param_range_current.json` was overwritten by every run whatever the family (in `PZAG17.3a` /
`PZAH17.1e` it described the `_spks` pickles), so ignore any copy still on disk. The slurm path
(`--use-slurm`) still writes no record. Before overwriting SMB copies, compare checksums: fit
pickles on SMB and BlackPasspo were not always identical.

**2026-11-15 FrameIndex refit of the PZAG22 sessions.** Until 2026-11-15, cottage_analysis
`reviews` lacked the FrameIndex fix of `synchronisation.generate_vs_df` (`9f422c3`,
cherry-picked as `9083052`): `find_monitor_frames` returns row indices of the frame log, which
were merged onto `FrameIndex`. When `FrameIndex` does not start at 0, the frame-log signals
(RS, motor speed, OF, depth) were attached early. Every PZAG22 recording starts 240–400
monitor frames in (1.7–2.8 s); every other `colasa` and `hey2` recording with a `FrameIndex`
column, including all paper RF sessions, is at 0 or 1 frame (7 ms, negligible). All sync-dependent fits of the 8
PZAG22 sessions (`PZAG22.1a_S20260128` and the 7 `MOTOR_ONLY_V1_SESSIONS`;
`PZAG22.1b_S20260303b` excluded) were redone on NEMO in the run directory
`/nemo/lab/znamenskiyp/home/users/blota/frameindex_refit/` (`src/` snapshot, `JOBS.txt`, per-session
`results/`):
- RS/OF (`sphere`, `treadmill_frames`, trial-average `treadmill`, plateau, dF/F, 11 configurations):
  [refit_rsof_batched.py](../v1_depth_map/precompute_data/refit_rsof_batched.py);
  closed-loop depth (S20260128):
  [refit_closedloop_depth.py](../v1_depth_map/precompute_data/refit_closedloop_depth.py);
  treadmill depth: [refit_treadmill_depth.py](../v1_depth_map/precompute_data/refit_treadmill_depth.py)
  (all trials, odd trials, 5-fold; `_running` / `_notrunning` not refit, keep old values).
- Merged into `neurons_df.pickle` on NEMO with
  [merge_frameindex_refit.py](../v1_depth_map/precompute_data/merge_frameindex_refit.py) (job
  `64061038`, log `merge_log_cn082.json`), then copied to BlackPasspo. The
  `_treadmill_trial_average_plateau` and `_treadmill_model` depth columns were **added**: they had
  never been merged into these `neurons_df` before.
- RFs refit with the fixed sync: closed loop of S20260128 (array `64061039`), spikes in
  `neurons_df_spks.pickle`, dF/F in `neurons_df_dffs.pickle`; treadmill RFs with
  [rf_fit_treadmill.py](../v1_depth_map/precompute_data/rf_fit_treadmill.py) in
  `neurons_df_rf_only_treadmill{,_spks}.pickle` (previous files backed up in all 8 sessions, §7).
  As of 2026-11-15, the `rf_*` columns inside S20260128 `neurons_df.pickle` were still the buggy
  dF/F fit.
- Effect: trial-average treadmill preferred RS/OF old vs new Spearman 0.5–0.7 over all ROIs; well-fit
  cells' ellipse angle moves 1–5°. The 15° nasal RF shift reported for S20260128 was this bug: the fixed
  closed-loop dF/F fit has median azimuth 67.5° (old `ccyp_l5_3d_vision` extraction 72.5°, buggy
  27.5°), consistent with the intrinsic map; spike and dF/F centres agree.
- Investigation notes (steps, run log, comparison tables, provenance CSV, one-off scripts):
  `rf_center_check/` in the run directory; comparison tables also in
  `/Volumes/BlackPasspo/agent_cache/rf_center_check/`.

---

## 7. Backups & Superseded Data

Inventory of displaced files and folders preserved on disk. Paths are relative to the session folder
under `/Volumes/BlackPasspo/v1_depth_map/processed/<project>/<mouse>/<session>/` unless stated.

| Content | Path | Notes |
| :--- | :--- | :--- |
| Pre-fix 2P traces, `PZAG16.3c_S20250401` | `suite2p_rois_annotated_0/plane0/stale_pre_20260824/` | Pre-middle-frame offset extraction |
| Pre-refit `neurons_df` | `neurons_df.pickle.pre_nemo_refit_backup` | Replaced by merged file |
| Pre-plateau depth fit `neurons_df` | `neurons_df.pickle.pre_plateau_depthfit_backup` | Replaced by plateau single frames |
| Pre-migration `neurons_df` | `neurons_df.pickle.pre_treadmill_migration_backup` | Preserved before column migration |
| Pre-tightened bounds `neurons_df` | `neurons_df.pickle.pre_g2d_treadmill_trial_average_plateau_paramrange_refit_20260828_backup` | Preserved before tightened bounds refit |
| Pre-seed-fix treadmill depth fits `neurons_df` (4 motor sessions, BlackPasspo and NEMO) | `neurons_df.pickle.pre_depth_seed_fix_backup` | 2026-11-14, before merging the fixed-seed treadmill depth refit (§6); merge logs `analysis/treadmill_depth_refit/merge_log_*.json` |
| Pre-FrameIndex-fix `neurons_df` (8 PZAG22 sessions) | `neurons_df.pickle.pre_frameindex_fix_backup` | 2026-11-15, before merging the FrameIndex refit (§6). On NEMO for all 8 sessions (merge log `frameindex_refit/merge_log_cn082.json`); on BlackPasspo only `PZAG22.1a_S20260317`, backed up before the merged NEMO files were copied over |
| Pre-FrameIndex-fix treadmill RF fits (8 PZAG22 sessions) | `neurons_df_rf_only_treadmill.pickle.pre_frameindex_fix_backup` | 2026-11-15, before the treadmill RF refit with the fixed sync (§6); on BlackPasspo for all 8 sessions |
| Wide-range fit pickles (4 motor sessions) | `paramrange_backup_wide_range_20260828/` | Includes `param_range_backup.json` |
| Wide-range trial-average plateau pickles, 3 sessions from 2025 | `paramrange_refit_backup_20261116/` | 2026-11-16, before the `TREADMILL_PARAM_RANGE` refit (§6); `neurons_df.pickle.pre_paramrange_refit` inside; `PZAG16.3c` Aug 22 pickles recovered from SMB in `from_smb_pre_refit/` |
| Pre-2026-08-20 size-control outputs | `stale_pre_20260820/` | 3 hey2 sessions |
| Pre-stationary-fix decoder results (84 hey2 sessions) | `/Volumes/BlackPasspo/v1_depth_map/processed/backups/decoder_results_pre_still_fix_20261031/<mouse>/<session>/decoder_results.pickle` (absolute) | Old "Still" bin (~7 s of smoothed samples) and zero-placeholder `y_preds_all`; replaced 2026-10-31 by the methods definition (max raw RS over preceding 1 s < 5 cm/s, `find_stationary_samples`, cottage_analysis cb5e66e) with [regenerate_production_still.py](../v1_depth_map/precompute_data/regenerate_production_still.py): no refit, predictions rebuilt from the per-fold outputs, accuracy and confusion matrices unchanged; median closed-loop stationary n 1418 -> 2531, accuracy 0.135 -> 0.151 (`still_regeneration.csv` in the backup folder) |
| Pre-stationary-fix decoder results on NEMO (same 84 sessions) | `decoder_results.pickle.pre_still_fix_20261031_backup` | Regenerated on NEMO with `regenerate_production_still.sbatch` (run dir `ver_rev1/still_regen/`); identical stationary bins to the local run |

---

## 8. Reference Execution Commands

```bash
# Batch analysis pipeline (in v1_depth_map/batch_analysis/batch_analysis/)
python analyze_all_sessions.py

# Motor cut ridge decoders
python run_full_cut.py

# Trial-averaged model fits
python run_trial_average_fits.py

# RS/OF simulation control
python v1_depth_map/precompute_data/fit_revision_simulation.py

# Size control pipeline (in v1_depth_map/batch_analysis/batch_size_control/)
python size_control_all_sessions.py

# Treadmill column invariant check (read-only verification)
python v1_depth_map/revisions/migrate_treadmill_columns.py --check
```

---

## 9. Frame matching and the November 2026 refits

Summary of `notes/09`–`11` (deleted after the release; full copies in
`/Volumes/BlackPasspo/agent_cache/notes_backup/`, and in git history at `a552328`).

**Frame matching.** The stimulus of each monitor frame is read from `FrameLog.csv` by its
`FrameIndex` column (`cottage_analysis` `9083052`, on `reviews` since 15 Nov 2026).
`synchronisation.ROW_MATCHED_PROJECTS` is empty on `main` and on `release/paper`. Matching by
row, as before, is one monitor frame (7 ms) late when the log starts at `FrameIndex` 1 and
1.7–2.8 s late in the PZAG22 treadmill recordings. The 2022 recordings (`PZAG3.4f`, `PZAH6.4b`)
have no `FrameIndex` column and are matched by row; their logs start with the first frame.

**What was refit with `FrameIndex` matching:**

| What | Sessions | When |
| :--- | :--- | :--- |
| All fits (RS/OF, depth, dF/F RF, spike RF) | 13 main-dataset sessions with an offset log: `PZAH10.2d_S20230613`, `S20230628`, `S20230703`; `PZAH10.2f_S20230609`, `S20230615`, `S20230623`, `S20230627`, `S20230912`; `PZAH8.2f_S20230214`, `S20230313`; `PZAH8.2h_S20230202`, `S20230224`, `S20230303` | 28 Nov |
| Closed-loop depth, RS/OF, single-depth RFs | `PZAH17.1e_S20250313`, `PZAG16.3b_S20250226` | 30 Nov |
| Treadmill depth (plateau) | `PZAG16.3c_S20250401` | 30 Nov |
| All sync-dependent fits | 8 PZAG22 sessions | 15 Nov (§6) |
| Gratings chain (`neurons_df_sftf.pickle`, `cache_gratings/`) | the six grating sessions | 29 Nov |
| Depth decoders | already `FrameIndex`-matched since the 17–18 Nov rerun | — |

The same campaign fixed the open-loop session list (two playback recordings of
`PZAH10.2f_S20230606` and `S20230615` had the wrong Flexilims `protocol`: 34 → 36 open-loop
sessions), ran the 5-fold open-loop `g2d` fit on `ast_neuropil=False` traces for 35 sessions,
and replaced the last 2024 neuropil-on fits (`PZAH10.2f_S20230908`, `PZAG3.4f_S20220504`,
`PZAG3.4f_S20220503`).

**Still row-matched in the production files; no figure reads them** (they are removed from the
copies shipped in the data package):
- `*_running_treadmill` / `*_notrunning_treadmill` depth columns of `PZAG16.3c_S20250401` and
  of the 8 PZAG22 sessions (`refit_treadmill_depth.py` carries them over);
- `PZAG16.3c_S20250401`: the per-frame treadmill RS/OF fits (`*_treadmill` columns and
  `fit_rs_of_tuning_*_treadmill*.pickle` other than `trial_average_legacy_plateau`), and the
  `_treadmill_model` / `_treadmill_trial_average_model` variants, depth columns included;
- `neurons_df_sftf_spks.pickle` of the grating sessions, and the spike variants read by
  reviewer notebooks;
- sessions with an offset log that no figure uses: `PZAH10.2d_S20230728`, `PZAH8.2h_S20230314`
  and three excluded sessions.

The figure notebooks read only the trial-average plateau treadmill fits
(`load_treadmill_population_neurons_df(per_frame_treadmill=False)`, the default since
`10c771b`); `revisions/treadmill.ipynb` and the frozen presentations need
`per_frame_treadmill=True`.

**Things to know:**
- The depth fit is not bit-reproducible: unaffected sessions change by ~1e-5 and a minority of
  poorly constrained ROIs land in another optimum. Depth-selective counts move by at most a
  few cells per session.
- `depth_tuning_test_*_closedloop_notrunning` is filled only in the refit sessions and NaN
  elsewhere. No figure reads these columns.
- `neurons_df_spks.pickle` copies the non-RF columns at build time, but notebooks take only its
  `rf_*` columns (`pipeline_utils.load_neurons_df`), so a stale copy there is harmless.
- Multi-CPU RS/OF fit jobs were 10–100× too slow (BLAS oversubscription); use the ROI-batch
  arrays (`fit_rsof_array`, `refit_rsof_batched.py`, 1 thread).
- Rebuilding all figure caches takes about 10 h on the laptop and 5.5 h on NEMO.
- Fig S7 simulated responses were regenerated on 30 Nov (motorised-wheel trace files of the four
  treadmill sessions, free-locomotion simulation of `PZAG16.3c_S20250401`). The fit script
  simulates in memory, so a stale trace file only affects the example panel.
- Fig S10 panel F (direction preference, χ² p = 0.0335 at implied DSI > 1/3) is fragile: it
  depends on the cut-off, on the number of bins and on the cell selection (p = 0.96 with the
  model-free `dir_selective` selection).
- Metadata not cleaned, no effect on figures: Flexilims `protocol` disagrees with the recording
  name for `PZAH8.2i_S20230220` `R173257` and `R183541`, `PZAH8.2f_S20230210_R181229` and
  `PZAH10.2f_S20230626_R174919_Fourier`.

**Backups from this campaign** (same folders as §7 unless stated):

| Content | Name |
| :--- | :--- |
| Before the open-loop 5-fold refit (38 sessions) | `neurons_df.pickle.bak_20261127` (BlackPasspo), `.bak_20261127_pre_ol_k5` (NEMO) |
| Before the `FrameIndex` resync (13 sessions) | `*.bak_20261128_pre_index_sync`; on NEMO also `fits_row_sync_backup_20261128/` |
| Before the revision-session refits | `neurons_df.pickle.pre_frameindex_fix_backup[_20261130]`, `.pre_frameindex_rf_dffs_20261130`, `neurons_df_spks.pickle.pre_frameindex_rf_spks_20261130` |
| Per-session caches | `psth_crossval.pkl.bak_pre_refit`, `rs_stats.pkl.bak_pre_refit` |
| Figure caches | `*.bak_pre_refit`, `*.bak_34sessions` (moved to `analysis_removed_20261129/` locally); `*.bak_20261129_pre_refresh` on NEMO |
| Row-matched gratings | `sftf_regen_frameindex_202611/production_row_matched_backup_20261129/` (NEMO and `agent_cache/`) |
| Fig S7 simulated files | NEMO `slurm_jobs/simulated_traces_regen_20261130/backup/`, `agent_cache/simulated_traces_backup_20261130/` |
| Offline database | `offline_database.json.bak_20261115` is a 14 Nov snapshot |

NEMO run folders (`/nemo/lab/znamenskiyp/home/users/blota/slurm_jobs/`):
`openloop_rsof_refit_20261127/`, `depth_rf_refit_20261127/`, `index_sync_refit_20261128/`,
`decoder_caches_36sessions_20261128/`, `revision_frameindex_refit_20261129/`,
`simulated_traces_regen_20261130/`; and `sftf_regen_frameindex_202611/` one level up.
