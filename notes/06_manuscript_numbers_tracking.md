# 06 - Manuscript Numbers Tracking & Audit

This document lists every pipeline-tracked number cited in the manuscript (`body.tex`, Overleaf/Dropbox copy under `v1_depth_map Nature/body.tex`, shared by `v1_depth_map_nature.tex` and `v1_depth_map_biorxiv.tex`) next to its value in the stats pipeline (`stats/generated/*.yaml`, compiled into `MANUSCRIPT_STATS.md` / `manuscript_stats.tex`). How the pipeline works is described in [05_manuscript_statistics.md](./05_manuscript_statistics.md).

> [!IMPORTANT]
> **Status (2026-12-01, final re-audit)**
> - **Stats column**: matches `MANUSCRIPT_STATS.md` compiled on 2026-12-01 07:56:37 (363 metrics, 16 notebooks, 0 hand-entered).
> - **Paper column and line numbers**: from a full read of `body.tex` on 2026-12-01 (saved 2026-11-30 22:25, 811 lines).
> - 🟢 **All pipeline-tracked numbers in `body.tex` are in sync with `MANUSCRIPT_STATS.md`**, including Extended Data Table 1 (`L594–L601`) and Extended Data Table 2 (`L606–L660`, byte-for-byte identical to `v1_depth_map/stats/extended_data_table_stats.tex`).
> - All previously flagged Methods items (`DSI > 0.33` / `2` at `L523, L528`) and minor catches (`"backward motion"` at `L138`, `p_Holm = 0.032` at `L799, L801`) are resolved.
> - All numbers in `body.tex` are literals (no `\stat...` macros in use), so drift is only caught by audits like this one.

---

## 1. Paper needs updating

None — all previously flagged mismatches and minor catches have been resolved in `body.tex`.

---

## 2. Audit tables

Only numbers tracked by the stats pipeline are listed. Static parameters (setup geometry, stimulus parameters, fit bounds) are not tracked here; the ones checked against code are in Section 3. All line numbers refer to `body.tex`.

### 2.1 Figure 1 (Depth selectivity)

| Line | Context | Value in `body.tex` | Macro | Stats | Status |
| :---: | :--- | :---: | :--- | :---: | :---: |
| L31 | Fig 1j depth-selective neurons | $N$ = 27,022 | `\statFigOneDepthNeurons` | 27,022 | 🟢 |
| L33 | Fig 1l sessions | $N$ = 59 | `\statFigOneEightDepthSessions` | 59 | 🟢 |
| L34 | Fig 1m sessions | $N$ = 84 | `\statFigOneTotalSessions` | 84 | 🟢 |
| L35 | Fig 1n mice / sessions | 4 mice, 19 sessions | `\statFigOneMultidayMice` / `Sessions` | 4 / 19 | 🟢 |
| L37 | Fig 1p pairs / neurons | 374 pairs, 234 neurons | `\statFigOneMultidayPairs` / `TrackedNeurons` | 374 / 234 | 🟢 |
| L37, L53 | Fig 1p correlation | $r = 0.818$, $p < 0.0001$ | `\statFigOneMultidayPrefDepthR` / `Pval` | 0.818 / $p < 0.0001$ | 🟢 |
| L43 | 5-depth / 8-depth sessions | 25 sessions; 59 sessions | `\statFigOneFiveDepthSessions` / `EightDepthSessions` | 25 / 59 | 🟢 |
| L45 | Neurons / sessions / mice | 59,937 / 84 / 7 | `\statFigOneTotalNeurons` / `TotalSessions` / `TotalMice` | 59,937 / 84 / 7 | 🟢 |
| L45, L142 | Depth-selective | 45.1% (27,022 of 59,937) | `\statFigOnePctDepthNeurons` / `DepthNeurons` | 45.1% / 27,022 | 🟢 |

### 2.2 Figure 2 (RS/OF integration, open loop) & Ext. Data Fig 6

| Line | Context | Value in `body.tex` | Macro | Stats | Status |
| :---: | :--- | :---: | :--- | :---: | :---: |
| L69 | Fig 2e sessions | $N$ = 84 | `\statFigTwoModelSessions` | 84 | 🟢 |
| L72, L73 | Fig 2h–j neurons | $N$ = 4,270 | `\statFigTwoOpenLoopNeurons` | 4,270 | 🟢 |
| L74 | Fig 2k sessions | $N$ = 36 | `\statFigTwoDecoderTotalSessions` | 36 | 🟢 |
| L75 | Fig 2l sessions | $N$ = 29 | `\statFigTwoDecoderEightDepthSessions` | 29 | 🟢 |
| L79 | Additive & conjunctive vs others | all $p < 0.0001$ | `\statFigTwoModelComparisonPval` | $p < 0.0001$ | 🟢 |
| L84 | Peak amplitude ratio | median 0.99, $p = 0.763$ | `\statFigTwoAmpRatioMedian` / `Pval` | 0.99 / 0.763 | 🟢 |
| L84 | Preferred RS closed vs open | $r = 0.483$, $p < 0.0001$ | `\statFigTwoRSCorrR` / `Pval` | 0.483 / $p < 0.0001$ | 🟢 |
| L84 | Preferred OF closed vs open | $r = 0.526$, $p < 0.0001$ | `\statFigTwoOFCorrR` / `Pval` | 0.526 / $p < 0.0001$ | 🟢 |
| L86 | Fig 2k open − closed decoding error | median 0.34 octaves, $p = 0.0017$ | `\statFigTwoDecoderErrDiffMedian` / `Pval` | 0.34 / 0.0017 | 🟢 |
| L301 | Methods open-loop sessions | 36 (7 with 5 depths, 29 with 8 depths) | `\statTableSOneOpenLoopSessions`, `\statSuppOpenloopRSCorr{Five,Eight}DepthsSessions` | 36 (7 / 29) | 🟢 |
| L402 | Model comparison neurons | 21,327 of 27,022 (84 sessions, 7 mice) | `\statFigTwoModelNeurons` / `\statFigOneDepthNeurons` | 21,327 / 27,022 | 🟢 |
| L408 | Open-loop neurons | 4,270 of 9,824 (36 sessions, 7 mice) | `\statFigTwoOpenLoopNeurons` / `TotalDepthNeurons` / `Sessions` / `Mice` | 4,270 / 9,824 / 36 / 7 | 🟢 |
| L744 | S6c 5-depth open-loop RS corr | mean $r = -0.02$, range $-0.26$ to 0.11 (7 sessions, 2 mice) | `\statSuppOpenloopRSCorrFiveDepths*` | same | 🟢 |
| L744 | S6d 8-depth open-loop RS corr | mean $r = 0.01$, range $-0.17$ to 0.17 (29 sessions, 5 mice) | `\statSuppOpenloopRSCorrEightDepths*` | same | 🟢 |

### 2.3 Figure 3 (Motorized wheel) and Ext. Data Fig 7 (simulation)

| Line | Context | Value in `body.tex` | Macro | Stats | Status |
| :---: | :--- | :---: | :--- | :---: | :---: |
| L90, L102 | Fig 3f correlation | $r = 0.778$, $p < 0.0001$ | `\statFigThreeMotorizedDepthR` / `Pval` | 0.778 / $p < 0.0001$ | 🟢 |
| L102 | Fig 3f neurons | $N$ = 227 | `\statFigThreeMotorizedDepthNeurons` | 227 | 🟢 |
| L90 | Fig 3g fastest RS bins | 44%, 100/227 | `\statFigThreePrefRSAboveRangePct` / `N` | 44% (100/227) | 🟢 |
| L90 | Fig 3g peaked at intermediate speeds | 39%, 88/227 | `\statFigThreePrefRSWithinRangePct` / `N` | 39% (88/227) | 🟢 |
| L107, L416 | Fig 3k neurons / sessions / mice | 227 / 4 / 4 | `\statFigThreePolarNeurons` / `Sessions` / `Mice` | 227 / 4 / 4 | 🟢 |
| L107, L416 | Elongation $> 1.4$ | 214/227 | `\statFigThreeElongationCutoffRatio` | 214/227 | 🟢 |
| L109 | Fig 3m neurons, $k$ | $N$ = 214, $k = 3$ | `\statFigThreeElongatedNeurons` / `VonMisesK` | 214 / 3 | 🟢 |
| L416 | Fig 3m components | 4°, 43°, 90° (weights 18%, 70%, 12%) | `\statFigThreeVonMisesComponents` | $4^\circ$ (18%), $43^\circ$ (70%), $90^\circ$ (12%) | 🟢 |
| L115 | Orientation near 0°, $[-22.5^\circ, 22.5^\circ)$ | 67/214, 31.3% (4 sessions, 4 mice) | `\statFigThreeOrientationZeroN` / `Pct` | 67/214, 31% (raw 31.31) | 🟢 |
| L115 | Orientation near 90°, $[67.5^\circ, 112.5^\circ)$ | 18.2% | `\statFigThreeOrientationNinetyPct` | 18% (raw 18.22) | 🟢 |
| L115 | Orientation near 45°, $[22.5^\circ, 67.5^\circ)$ | 48.1% | `\statFigThreeOrientationFortyFivePct` | 48% (raw 48.13) | 🟢 |
| L418 | Real data elongated | 94% (214/227) | `\statFigThreeElongationCutoffPct` / `Ratio` | 94% (214/227) | 🟢 |
| L756 | S7c neurons | $N$ = 326 | `\statSuppSimulFreeNeurons` | 326 | 🟢 |
| L418, L757 | Simulation, free running | 306/326 (94%; 93.9% in caption) | `\statSuppSimulFreeElongatedRatio` / `Pct` | 306/326 (94%, raw 93.87) | 🟢 |
| L418, L757 | Simulation, motorized | 22/227 (9.7%) | `\statSuppSimulMotorElongatedRatio` / `Pct` | 22/227 (10%, raw 9.69) | 🟢 |
| L757 | S7d neurons / sessions / mice | 227 / 4 / 4 | `\statSuppSimulMotorNeurons` / `Sessions` / `Mice` | 227 / 4 / 4 | 🟢 |

### 2.4 Figure 4, Ext. Data Figs 8–9 (Receptive fields, V1 map)

| Line | Context | Value in `body.tex` | Macro | Stats | Status |
| :---: | :--- | :---: | :--- | :---: | :---: |
| L128 | Fig 4e correlation | $r = 0.518$, $p < 0.0001$ | `\statFigFourPopR` / `Pval` | 0.518 / $p < 0.0001$ | 🟢 |
| L128 | Fig 4e N | 1,009 neurons, 5 sessions, 4 mice | `\statFigFourPopNeurons` / `Sessions` / `Mice` | 1,009 / 5 / 4 | 🟢 |
| L130, L490 | Fig 4i–k N & pairs | 16,952 neurons, 6,516,289 pairs, 84 sessions, 7 mice | `\statFigFourRFDist{Neurons,Pairs,Sessions,Mice}` | 16,952 / 6,516,289 / 84 / 7 | 🟢 |
| L136, L782 | Depth gradient (corrected) | $p < 0.0001$ | `\statSuppNineGradientPvalCorrected` | $2.81 \times 10^{-9}$ | 🟢 |
| L136, L784 | Depth gradient (uncorrected) | $p = 0.038$ | `\statSuppNineGradientPvalUncorrected` | 0.0382 | 🟢 |
| L769 | S8d | 1,009 neurons, 5 sessions, 4 mice; contra $r = 0.333$, ipsi $r = 0.031$, $p < 0.0001$ | `\statSuppEightRFCorr*` | same | 🟢 |
| L770 | S8e | 46.2%, $N$ = 89 sessions | `\statSuppEightSigRFMedianTotal` / `SessionsTotal` | 46.2% / 89 | 🟢 |
| L771 | S8f | 1,009 neurons; $r = 0.560$, $p < 0.0001$ | `\statSuppEightPeakDepthNeurons` / `R` / `Pval` | same | 🟢 |
| L781, L782 | S9b–e | $N$ = 16,952 neurons, 84 sessions | `\statSuppNineRFNeuronsTotal` / `RFSessionsTotal` | 16,952 / 84 | 🟢 |
| L783 | S9f corrected | near 3,356, mid 7,203, far 6,393 | `\statSuppNine{Near,Mid,Far}Corrected` | 3,356 / 7,203 / 6,393 | 🟢 |
| L784 | S9g–h uncorrected | 4,177 / 8,016 / 4,759 | `\statSuppNine{Near,Mid,Far}Uncorrected` | 4,177 / 8,016 / 4,759 | 🟢 |

### 2.5 Gratings (main text, Discussion, Methods, Ext. Data Fig 10)

The main text (L138) quotes the Holm-corrected p-values as "$p$", rounded to 3 decimals.

| Line | Context | Value in `body.tex` | Macro | Stats | Status |
| :---: | :--- | :---: | :--- | :---: | :---: |
| L138 | "more than half of depth selective neurons" SF/TF tuned | (derived) | `\statRevGratBothN` / `DepthNeurons` | 390/693 = 56% | 🟢 Consistent |
| L138, L799 | S10g depth vs grating speed | $N$ = 390, $r = -0.16$, $p = 0.032$ | `\statRevGratSpeedDepth{N,Rho,PHolm}` | 390 / -0.16 / 0.0324 | 🟢 |
| L138, L800 | S10h depth vs TF | $N$ = 390, $r = 0.06$, $p = 1.0$ | `\statRevGratTfDepth{N,Rho,PHolm}` | 390 / 0.06 / 1 | 🟢 |
| L138, L801 | S10i depth vs SF | $N$ = 390, $r = 0.35$, $p = 0.032$ | `\statRevGratSfDepth{N,Rho,PHolm}` | 390 / 0.35 / 0.0324 | 🟢 |
| L138, L802 | S10j SF vs OF | $N$ = 334, $r = -0.40$, $p = 0.005$ | `\statRevGratSfOf{N,Rho,PHolm}` | 334 / -0.40 / 0.005 | 🟢 |
| L156 | Discussion: TF shift with running speed | $\sim 0.1$ octaves per octave | `\statRevGratTfShiftDepthMedian` / `OtherMedian` | 0.13 / 0.09 | 🟢 Consistent |
| L305, L795 | Gratings sessions / mice | 6 sessions, 2 mice | `\statRevGratSessions` / `Mice` | 6 / 2 | 🟢 |
| L795 | S10d overlap | 390 observed vs 342.4 expected, $p < 0.0001$ | `\statRevGratBothN` / `BothExpectedN` / `\statRevGratOverlapP` | 390 / 342.4 (342) / $p < 0.0001$ | 🟢 |
| L796 | S10e DSI | median 0.14 ($N$ = 390) vs 0.19 ($N$ = 1,039); $p = 0.92$ | `\statRevGratDsiMedianDepth` / `Other`, `OtherSftfNeurons`, `DsiP` | 0.14 / 0.19 / 1,039 / 0.922 | 🟢 |
| L138, L523, L528, L797 | S10f direction tuned | $\mathrm{DSI} > 0.33$, $N$ = 120 vs 359, $p = 0.034$ | `\statRevGratDirTunedN` / `OtherN`, `DirP` | $\mathrm{DSI} > 0.33$, 120 / 359 / 0.0335 | 🟢 |
| L534, L805 | S10m speed-modulated TF curves | $N$ = 220 | `\statRevGratSpeedCurvesTfN` | 220 | 🟢 |
| L534, L806 | S10n speed-modulated SF curves | $N$ = 341 | `\statRevGratSpeedCurvesSfN` | 341 | 🟢 |

### 2.6 Methods, Extended Data Tables 1–2, Ext. Data Figs 2–4

| Line | Context | Value in `body.tex` | Macro | Stats | Status |
| :---: | :--- | :---: | :--- | :---: | :---: |
| L303 | 5-depth cohort | 2 mice (25 sessions) | `\statSuppDepthPopFiveDepthMice`, `\statFigOneFiveDepthSessions` | 2 / 25 | 🟢 |
| L303 | 8-depth cohort | 5 mice (59 sessions) | `\statSuppDepthPopEightDepthMice` / `Sessions` | 5 / 59 | 🟢 |
| L303 | Frame timing | 91.5 ± 0.9% of frames at 144 Hz; 127 ± 2 Hz | `\statSuppFrameTargetPct` / `FrameRate` | 91.5 ± 0.9% / 127 ± 2 Hz | 🟢 |
| L303 | Display lag | 26.4 ± 0.1 ms | `\statSuppDisplayLag` | 26.4 ± 0.1 ms | 🟢 |
| L330, L687 | Eye tracking (S2k–l) | 16 sessions, 2 mice | `\statSuppEyeSessions` / `Mice` | 16 / 2 | 🟢 |
| L681 | S2a–b sessions | 5 depths $N$ = 25, 8 depths $N$ = 59 | `\statFigOneFiveDepthSessions` / `EightDepthSessions` | 25 / 59 | 🟢 |
| L702 | S3j sessions / mice | GCaMP6f 70 sessions, 6 mice; GCaMP6s 14 sessions, 1 mouse | `\statSuppDepthPopSixf*` / `Sixs*` | 70 / 6; 14 / 1 | 🟢 |
| L702 | S3j medians | 24.6% and 80.3% | `\statSuppDepthPopSixfMedianPctDepthTuned` / `Sixs...` | 24.6% / 80.3% | 🟢 |
| L703 | S3k | 25 sessions, 2 mice, 19,674 neurons | `\statSuppDepthPopFiveDepth*` | 25 / 2 / 19,674 | 🟢 |
| L703 | S3l | 59 sessions, 5 mice, 7,348 neurons | `\statSuppDepthPopEightDepth*` | 59 / 5 / 7,348 | 🟢 |
| L717 | S4c N | 314 neurons, 3 sessions, 2 mice | `\statSuppSizeControlNeurons` / `Sessions` / `Mice` | 314 / 3 / 2 | 🟢 |
| L717 | S4c 5 vs 10° | ratio 1.05, $p_{ratio} = 0.448$, $r = 0.769$, $p < 0.0001$ | `\statSuppSizeControl*FiveTen` | same | 🟢 |
| L717 | S4c 5 vs 20° | ratio 1.00, $p_{ratio} = 0.778$, $r = 0.754$, $p < 0.0001$ | `\statSuppSizeControl*FiveTwenty` | same | 🟢 |
| L717 | S4c 10 vs 20° | ratio 1.00, $p_{ratio} = 0.872$, $r = 0.766$, $p < 0.0001$ | `\statSuppSizeControl*TenTwenty` | same | 🟢 |

The total number of animals (L285) is exported by `methods_dataset_tables` (`\statTableSOneTotalMice`, 12): see Section 3.

Extended Data Table 1 (L594–601). Every cell is exported by `methods_dataset_tables`: `\statTableSOne<Row>{Mice,Sex,Indicators,Sessions,Neurons}` with `<Row>` = `ClosedLoop`, `SizeControl`, `EyeTracking`, `Motorized`, `OpenLoop`, `Gratings`, `Multiday`, `Multidepth`. All eight rows match `MANUSCRIPT_STATS.md`.

| Line | Experiment | Mice | Sex | Sessions (`body.tex` / stats) | Neurons (`body.tex` / stats) | Macros | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| L594 | Closed loop | 7 | 1M, 6F | 84 / 84 | 59,937 / 59,937 | `\statTableSOneClosedLoop*`; `\statFigOneTotal*` | 🟢 |
| L595 | Size control | 2 | 2F | 3 / 3 | 1,441 / 1,441 | `\statTableSOneSizeControl*`; `\statSuppSizeControl*` | 🟢 |
| L596 | Eye tracking | 2 | 1M, 1F | 16 / 16 | 18,625 / 18,625 | `\statTableSOneEyeTracking*`; `\statSuppEye*` | 🟢 |
| L597 | Motorized wheel | 4 | 3M, 1F | 4 / 4 | 2,573 / 2,573 | `\statTableSOneMotorized*`; `\statFigThreePolar*` | 🟢 |
| L598 | Open loop | 7 | 1M, 6F | 36 / 36 | 23,921 / 23,921 | `\statTableSOneOpenLoop*`; `\statFigTwoOpenLoop*` | 🟢 |
| L599 | Drifting gratings | 2 | 2F | 6 / 6 | 3,012 / 3,012 | `\statTableSOneGratings*`; `\statRevGrat*` | 🟢 |
| L600 | Multi-day tracking | 4 | 3M, 1F | 19 / 19 | 11,518 / 11,518 | `\statTableSOneMultiday*`; `\statFigOneMultiday*` | 🟢 |
| L601 | Multi-depth RF | 4 | 3M, 1F | 5 / 5 | 3,799 / 3,799 | `\statTableSOneMultidepth*`; `\statFigFourPop*` | 🟢 |

The table has no total row. If one is added, it should read 79,268 (`\statTableSOneTotalRecordedNeurons`).

Extended Data Table 2 (L606–660; rows L622–656) is auto-generated from the notebook YAMLs (`v1_depth_map/stats/extended_data_table_stats.tex`) and is byte-for-byte identical to it.

---

## 3. Static parameters and hand-checked values

These are not exported by the pipeline.

Checked against code on 2026-11-12 (line numbers refreshed for `body.tex` on 2026-12-01):

| Line | Parameter | Value in `body.tex` | Code |
| :---: | :--- | :--- | :--- |
| L299, L416 | Motorized wheel grid | 30 combinations | 5 speeds × 6 optic flow speeds |
| L334 | Saccade threshold | 70 deg/s, "a change of $\sim 5$ degrees per frame" | `figsupp2_speed.ipynb`; 70 deg/s at ~15 Hz ≈ 4.7 deg/frame |
| L414 | Motorized analysis window | ~2 s at 61 cm/s, ~9.5 s at 3.8 cm/s | consistent with the 7.7 cm/s² ramp |
| L416 | Motorized fit bounds | 2.3–101 cm/s, 0.61–1688 °/s ($e^{0.5}$ padding) | recomputed |
| L528 | DSI permutation test | 20,000 permutations | `N_PERM = 20000` in `figsupp10_gratings.ipynb` |
| L532 | Grating correlation bootstrap | 20,000 iterations | `N_BOOTS = 20000` in `figsupp10_gratings.ipynb` |

Checked against Flexilims metadata and the Table 1 session list (line numbers refreshed for `body.tex` on 2026-12-01):

| Line | Parameter | Value in `body.tex` | Note |
| :---: | :--- | :--- | :--- |
| L285 | Animals | Twelve mice: 7 Emx1-Cre × Ai95D, 5 CamKII-tTA × TRE-GCaMP6s | 🟢 Exported: `\statTableSOneTotalMiceWord` (Twelve), `\statTableSOneTotalMice` (12), `\statTableSOneEmxMice` (7), `\statTableSOneGsixsMice` (5), from `methods_dataset_tables`. `\statSuppEightSigRFMiceTotal` (11) is a Fig S8 count and does not include PZAG22.1a (treadmill only) |
| L288 | Age at imaging | 3 to 7 months (up to 11 months) | 🟡 Max 11.4 months (PZAH10.2f, Flexilims birth dates are DD/MM/YYYY), so "up to 11" is right. Sessions: min 3.8, 5–95% 4.1–10.6, median 7.7, IQR 6.6–8.4 months; only 63% of sessions are 3–7 months, so "typically 3 to 7" understates the original cohort (6.5–11 months) |
| L313 | Field of view | ~573 µm (1 mouse), ~661 µm (7 mice), or ~860 µm (4 mice) | Updated in `body.tex` from the earlier 7/5 split |

Not checked: the 1,000 bootstrap iterations for the speed-modulated curves (L534). The decoder smoothing sentence (L537) is now fixed (0.5 s downsampling only, no moving average).

---

## 4. Exported metrics not cited in `body.tex`

Values and descriptions are in [MANUSCRIPT_STATS.md](../v1_depth_map/stats/MANUSCRIPT_STATS.md); they are not copied here. Note that several CIs, pairwise comparisons, and secondary test statistics (e.g., `DecoderErrDiffCI`, the 10 `figure2_rsof_integration` pairwise p-values, `PeakDepthMedianRatio`/`IQR`, `OverlapOR`, `DsiDiff`, and the `figsupp10_gratings` raw p-values and `SfRs*`) are now reported in Extended Data Table 2 (L622–656).

| Notebook | Macros | Note |
| :--- | :--- | :--- |
| `figure2_openloop` (5) | `\statFigTwoRSRatioMedian`, `RSRatioPval`, `DecoderFiveDepthSessions`, `DecoderMice`, `DecoderErrClosedLowerN` | `DecoderErrClosedLowerN` (31 of 36 sessions) could support "consistently higher" at L86 |
| `figure2_rsof_integration` (2) | `\statFigTwoClosedLoopConjunctiveNeurons`, `ConjunctiveThreshold` | L401 describes the threshold procedurally; L79 cites the summary `ModelComparisonPval` |
| `figure3_depth_cells` (6) | `\statFigThreePrefRSBelowRangeN` / `Pct`; `\statFigThreeOrientationFortyFiveN`, `OrientationNinetyN`, `OrientationMinusFortyFiveN` / `Pct` | Third Fig 3g group (39/227, 17%) is not mentioned at L90. L115 gives the count only for the 0° group (103/214 at 45° and 39/214 at 90° are available), and says negative slopes are "almost entirely absent" without the number (5/214, 2%) |
| `figsupp3_depth_pop` (6) | `\statSuppDepthPop{FiveDepth,EightDepth}MedianPrefDepth` / `PrefDepthIQR`, `KsStat`, `KsPval` | |
| `figsupp5_rsof` (10) | `\statSuppRSOFCorrOFDepth{R,Pval}`, `CorrRSDepthAll{R,Pval}`, `CorrRSDepthBin{One,Two,Three}{R,Pval}` | |
| `figsupp8_multidepth_receptive_fields` (7) | `\statSuppEightSigRF{Sessions,Median}{Single,Multi}`, `SigRFNeuronsTotal`, `SigRFSigNeuronsTotal`, `SigRFMiceTotal` | `SigRFMiceTotal` (11) is the Fig S8 mouse count; the Animals sentence uses `\statTableSOneTotalMice` (12, Section 3) |
| `figsupp9_v1_depth_map` (3) | `\statSuppNineAPCorrR`, `APCorrPval`, `APCorrCI` | The commented-out sentence that cited the AP correlation is no longer in `body.tex`; p is a hierarchical bootstrap |
| `figsupp10_gratings` (34) | `DepthNeurons`, `RsofThreshold`, `RsofNeurons`, `PctDepth`, `SftfNeurons`, `PctSftf`, `PctBoth`, `PctBothExpected`; `SpeedCurves{Tf,Sf}{Sessions,Mice}`; `{Tf,Sf}Shift{Depth,Other}{CiLow,CiHigh,N,PZero,POne}`; `SfShift{Depth,Other}Median` (all prefixed `\statRevGrat`) | `DepthNeurons` (693) is implicit in L138 "more than half" |
| `methods_dataset_tables` (3) | `\statTableSOneTotalRecordedNeurons`, `\statTableSOneEmxMice`, `\statTableSOneGsixsMice` | 79,268 neurons; Table 1 has no total row. The line counts (7, 5) match the literals at L285 (the total, 12, is matched in Section 3) |

---

## 5. Maintaining this document

- Target manuscript file: `body.tex` in the Overleaf/Dropbox folder (`v1_depth_map Nature/body.tex`, input by `v1_depth_map_nature.tex` and `v1_depth_map_biorxiv.tex`). Do not track the legacy `v1_depth_map.tex`.
- After regenerating stats (`python run_figures_pipeline.py`, then `python -m v1_depth_map.stats.build_manuscript_stats`), update the Stats column and Section 1 for any value that changed.
- A full audit means reading `body.tex` from line 1, extracting all numeric tokens and comparing them against the `raw` / `formatted` YAML values in `MANUSCRIPT_STATS.md`. Line numbers here shift whenever `body.tex` is edited; refresh them at the next full audit.
- If the Overleaf/Dropbox folder is not readable from a sandboxed environment, copy `body.tex` into the repo root (untracked) for an audit.
