# Manuscript Statistics Manifest (Audit Dashboard)

*Compiled from figure notebook outputs at 2026-11-27 13:29:26.*

This document is compiled directly from statistics generated inside the figure notebooks.
Because each number is written by the exact code cell that generates the corresponding figure panel,
these values cannot drift out of sync with the figures.

> ✅ All 299 values were written by a notebook run.

---

## Figure 1: Virtual Depth Selectivity & Experience Independence

Source notebook: `figure1_depth_selectivity.ipynb` (notebook, generated 2026-11-18T13:22:47)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statFigOneTotalSessions` | `84` | 84 | notebook | Total two-photon imaging sessions for virtual depth experiment |
| `\statFigOneFiveDepthSessions` | `25` | 25 | notebook | Sessions with 5 virtual depths (6 cm to 600 cm) |
| `\statFigOneEightDepthSessions` | `59` | 59 | notebook | Sessions with 8 virtual depths (5 cm to 640 cm) |
| `\statFigOneTotalMice` | `7` | 7 | notebook | Total mice recorded in layer 2/3 of V1 |
| `\statFigOneMaleMice` | `1` | 1 | notebook | Male mice recorded in layer 2/3 of V1 (Methods L527) |
| `\statFigOneFemaleMice` | `6` | 6 | notebook | Female mice recorded in layer 2/3 of V1 (Methods L527) |
| `\statFigOneTotalNeurons` | `59,937` | 59937 | notebook | Total layer 2/3 excitatory neurons recorded |
| `\statFigOneDepthNeurons` | `27,127` | 27127 | notebook | Neurons exhibiting significant depth selectivity |
| `\statFigOnePctDepthNeurons` | `45.3\%` | 45.25918881492233 | notebook | Percentage of layer 2/3 neurons with depth selectivity |
| `\statFigOneMultidayMice` | `4` | 4 | notebook | Number of mice in multiday tracking experiment |
| `\statFigOneMultidaySessions` | `19` | 19 | notebook | Number of sessions across consecutive days |
| `\statFigOneMultidayPairs` | `374` | 374 | notebook | Consecutive day neuron pairs tracked |
| `\statFigOneMultidayTrackedNeurons` | `234` | 234 | notebook | Unique neurons tracked across consecutive days |
| `\statFigOneMultidayPrefDepthR` | `$r = 0.819$` | 0.818982070394985 | notebook | Spearman correlation of preferred depth on day N vs day N+1 (Fig 1P) |
| `\statFigOneMultidayPrefDepthPval` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap p-value over mice and sessions of day N vs day N+1 preferred depth correlation (Fig 1P) |

## Figure 2: Visuomotor Integration Models & Open-Loop Replay

Source notebook: `figure2_openloop.ipynb` (notebook, generated 2026-11-18T13:39:41)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statFigTwoOpenLoopTotalDepthNeurons` | `9,462` | 9462 | notebook | Total depth-selective neurons in open-loop sessions (Methods L624) |
| `\statFigTwoOpenLoopNeurons` | `3,961` | 3961 | notebook | Depth-selective neurons compared between closed and open loop (Fig 2H-J) |
| `\statFigTwoOpenLoopSessions` | `34` | 34 | notebook | Sessions contributing to the closed vs open loop comparison (Fig 2H-J) |
| `\statFigTwoOpenLoopMice` | `7` | 7 | notebook | Mice contributing to the closed vs open loop comparison (Fig 2H-J) |
| `\statFigTwoAmpRatioMedian` | `0.98` | 0.9846067879944977 | notebook | Median ratio of peak response closed vs open loop, the triangle in Fig 2H |
| `\statFigTwoAmpRatioPval` | `$p = 0.735$` | 0.7352 | notebook | Hierarchical bootstrap p-value of peak response closed vs open loop ratio |
| `\statFigTwoRSCorrR` | `$r = 0.470$` | 0.46985350243277335 | notebook | Correlation r of preferred running speed (closed vs open loop) |
| `\statFigTwoRSCorrPval` | `$p < 0.0001$` | 0.0 | notebook | Correlation p-value of preferred running speed (closed vs open loop) |
| `\statFigTwoRSRatioMedian` | `1.0454` | 1.0453666277718614 | notebook | Hierarchical bootstrap median of preferred running speed closed vs open loop ratio |
| `\statFigTwoRSRatioPval` | `$p = 0.209$` | 0.2087 | notebook | Hierarchical bootstrap p-value of preferred running speed closed vs open loop ratio |
| `\statFigTwoOFCorrR` | `$r = 0.536$` | 0.5357179168521328 | notebook | Correlation r of preferred optic flow speed (closed vs open loop) |
| `\statFigTwoOFCorrPval` | `$p < 0.0001$` | 0.0 | notebook | Correlation p-value of preferred optic flow speed (closed vs open loop) |
| `\statFigTwoDecoderTotalSessions` | `34` | 34 | notebook | Sessions for closed vs open loop SVM decoding (Fig 2K) |
| `\statFigTwoDecoderFiveDepthSessions` | `7` | 7 | notebook | Sessions with 5 depths in the decoder comparison (Fig 2K) |
| `\statFigTwoDecoderEightDepthSessions` | `27` | 27 | notebook | Sessions with 8 depths for confusion matrices (Fig 2L) |
| `\statFigTwoDecoderMice` | `7` | 7 | notebook | Mice contributing to the closed vs open loop decoder comparison (Fig 2K) |
| `\statFigTwoDecoderErrDiffMedian` | `0.31` | 0.31001527684661623 | notebook | Median across sessions of open minus closed loop decoding error, octaves (Fig 2K) |
| `\statFigTwoDecoderErrDiffCI` | `0.13--0.47` | [0.13206657689961876, 0.46684498148041254] | notebook | Hierarchical bootstrap 95% CI of the median open minus closed loop decoding error, octaves |
| `\statFigTwoDecoderErrDiffPval` | `$p = 0.0021$` | 0.0021 | notebook | Hierarchical bootstrap p-value (mice, sessions) of open minus closed loop decoding error |
| `\statFigTwoDecoderErrClosedLowerN` | `29` | 29 | notebook | Sessions with lower decoding error in closed than open loop (Fig 2K) |

Source notebook: `figure2_rsof_integration.ipynb` (notebook, generated 2026-11-18T13:42:35)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statFigTwoModelSessions` | `84` | 84 | notebook | Sessions included in model comparison analysis (Fig 2E) |
| `\statFigTwoModelNeurons` | `21,457` | 21457 | notebook | Depth-tuned neurons with at least one significant RS/OF model fit (Fig 2E) |
| `\statFigTwoClosedLoopConjunctiveNeurons` | `18,049` | 18049 | notebook | Depth-tuned neurons with significant conjunctive model fit in closed loop (Methods L621) |
| `\statFigTwoConjunctiveThreshold` | `0.0015` | 0.0015457551494470478 | notebook | Empirical null R² threshold for the 2D conjunctive model (Methods L638) |
| `\statFigTwoPvalRunningSpeedVsOpticFlow` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Running speed vs Optic flow: median difference -0.058, 95% CI [-0.095, -0.028], 20,000 resamples (Fig 2E) |
| `\statFigTwoPvalRunningSpeedVsRsOfRatio` | `$p = 0.0001$` | 0.0001 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Running speed vs RS/OF: median difference -0.071, 95% CI [-0.122, -0.039], 20,000 resamples (Fig 2E) |
| `\statFigTwoPvalRunningSpeedVsAdditive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Running speed vs Additive: median difference -0.318, 95% CI [-0.368, -0.284], 20,000 resamples (Fig 2E) |
| `\statFigTwoPvalRunningSpeedVsConjunctive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Running speed vs Conjunctive: median difference -0.364, 95% CI [-0.432, -0.327], 20,000 resamples (Fig 2E) |
| `\statFigTwoPvalOpticFlowVsRsOfRatio` | `$p = 0.438$` | 0.4381 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Optic flow vs RS/OF: median difference -0.012, 95% CI [-0.053, 0.017], 20,000 resamples (Fig 2E) |
| `\statFigTwoPvalOpticFlowVsAdditive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Optic flow vs Additive: median difference -0.261, 95% CI [-0.326, -0.199], 20,000 resamples (Fig 2E) |
| `\statFigTwoPvalOpticFlowVsConjunctive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Optic flow vs Conjunctive: median difference -0.302, 95% CI [-0.392, -0.264], 20,000 resamples (Fig 2E) |
| `\statFigTwoPvalRsOfRatioVsAdditive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by RS/OF vs Additive: median difference -0.247, 95% CI [-0.316, -0.177], 20,000 resamples (Fig 2E) |
| `\statFigTwoPvalRsOfRatioVsConjunctive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by RS/OF vs Conjunctive: median difference -0.292, 95% CI [-0.363, -0.239], 20,000 resamples (Fig 2E) |
| `\statFigTwoPvalAdditiveVsConjunctive` | `$p = 0.206$` | 0.2057 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Additive vs Conjunctive: median difference -0.046, 95% CI [-0.120, 0.027], 20,000 resamples (Fig 2E) |
| `\statFigTwoModelComparisonPval` | `$p < 0.0001$` | 5e-05 | notebook | Additive and Conjunctive models outperforming isolated speed and ratio models (Fig 2E): the largest of the 6 hierarchical-bootstrap p-values that claim rests on, floored at the 1/20,000 resolution limit |

## Figure 3: Motorized Wheel & Visuomotor Gain Modulation

Source notebook: `figure3_depth_cells.ipynb` (notebook, generated 2026-11-18T10:50:38)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statFigThreeMotorizedDepthNeurons` | `227` | 227 | notebook | Depth-tuned neurons compared between free locomotion and motorized wheel (Fig 3F) |
| `\statFigThreeMotorizedDepthR` | `$r = 0.778$` | 0.7783244206774644 | notebook | Spearman correlation of preferred depth (free locomotion) vs RS/OF ratio (motorized wheel) (Fig 3F) |
| `\statFigThreeMotorizedDepthPval` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap p-value over mice and sessions of the Fig 3F correlation |
| `\statFigThreePolarNeurons` | `227` | 227 | notebook | Neurons with significant 2D-Gaussian fit on motorized wheel (Fig 3K) |
| `\statFigThreePolarSessions` | `4` | 4 | notebook | Sessions in motorized wheel elongation analysis (Fig 3K) |
| `\statFigThreePolarMice` | `4` | 4 | notebook | Mice in motorized wheel elongation analysis (Fig 3K) |
| `\statFigThreeElongationCutoffRatio` | `214/227` | 214/227 | notebook | Fraction of neurons with elongation ratio > 1.4 (Fig 3K) |
| `\statFigThreeElongationCutoffPct` | `94\%` | 94.27312775330397 | notebook | Motorized wheel neurons with elongation ratio > 1.4 percentage (Fig 3K) |
| `\statFigThreeElongatedNeurons` | `214` | 214 | notebook | Neurons with elongated ellipses for orientation distribution (Fig 3M) |
| `\statFigThreeVonMisesK` | `3` | 3 | notebook | Best axial von Mises mixture number of components (Fig 3M) |
| `\statFigThreeVonMisesComponents` | `$4^\circ$ (18\%), $43^\circ$ (70\%), $90^\circ$ (12\%)` | $4^\circ$ (18\%), $43^\circ$ (70\%), $90^\circ$ (12\%) | notebook | Component centers and mixture weights for orientation distribution (Fig 3M) |
| `\statFigThreePrefRSBelowRangeN` | `39/227` | 39 | notebook | Neurons with preferred RS in the lowest bins (<5.39 cm/s: 3.81 cm/s bin or below 3.81 cm/s) (Fig 3G) |
| `\statFigThreePrefRSBelowRangePct` | `17\%` | 17.180616740088105 | notebook | Percentage of neurons with preferred RS in the lowest bins (<5.39 cm/s: 3.81 cm/s bin or below 3.81 cm/s) (Fig 3G) |
| `\statFigThreePrefRSWithinRangeN` | `88/227` | 88 | notebook | Neurons with preferred RS in the 3 middle bins (5.39-43.13 cm/s), i.e. non-monotonic in running speed (Fig 3G) |
| `\statFigThreePrefRSWithinRangePct` | `39\%` | 38.76651982378855 | notebook | Percentage of neurons with preferred RS in the 3 middle bins (5.39-43.13 cm/s), i.e. non-monotonic in running speed (Fig 3G) |
| `\statFigThreePrefRSAboveRangeN` | `100/227` | 100 | notebook | Neurons with preferred RS in the highest bins (>43.13 cm/s: 61 cm/s bin or above 61 cm/s) (Fig 3G) |
| `\statFigThreePrefRSAboveRangePct` | `44\%` | 44.052863436123346 | notebook | Percentage of neurons with preferred RS in the highest bins (>43.13 cm/s: 61 cm/s bin or above 61 cm/s) (Fig 3G) |
| `\statFigThreeOrientationZeroN` | `67/214` | 67 | notebook | Elongated neurons (elongation > 1.4) oriented around 0 deg ([-22.5, 22.5) deg) (Fig 3M) |
| `\statFigThreeOrientationZeroPct` | `31\%` | 31.308411214953267 | notebook | Percentage of elongated neurons oriented around 0 deg ([-22.5, 22.5) deg) (Fig 3M) |
| `\statFigThreeOrientationFortyFiveN` | `103/214` | 103 | notebook | Elongated neurons (elongation > 1.4) oriented around 45 deg ([22.5, 67.5) deg) (Fig 3M) |
| `\statFigThreeOrientationFortyFivePct` | `48\%` | 48.13084112149533 | notebook | Percentage of elongated neurons oriented around 45 deg ([22.5, 67.5) deg) (Fig 3M) |
| `\statFigThreeOrientationNinetyN` | `39/214` | 39 | notebook | Elongated neurons (elongation > 1.4) oriented around 90 deg ([67.5, 112.5) deg) (Fig 3M) |
| `\statFigThreeOrientationNinetyPct` | `18\%` | 18.22429906542056 | notebook | Percentage of elongated neurons oriented around 90 deg ([67.5, 112.5) deg) (Fig 3M) |
| `\statFigThreeOrientationMinusFortyFiveN` | `5/214` | 5 | notebook | Elongated neurons (elongation > 1.4) oriented around -45/135 deg ([112.5, 135) or [-45, -22.5) deg) (Fig 3M) |
| `\statFigThreeOrientationMinusFortyFivePct` | `2\%` | 2.336448598130841 | notebook | Percentage of elongated neurons oriented around -45/135 deg ([112.5, 135) or [-45, -22.5) deg) (Fig 3M) |

## Figure 4: Three-Dimensional Receptive Fields

Source notebook: `figure4_receptive_fields.ipynb` (notebook, generated 2026-11-18T13:50:17)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statFigFourPopNeurons` | `1,009` | 1009 | notebook | Depth-tuned neurons with significant multi-depth RFs (Fig 4E) |
| `\statFigFourPopSessions` | `5` | 5 | notebook | Multi-depth sessions contributing neurons (Fig 4E) |
| `\statFigFourPopMice` | `4` | 4 | notebook | Mice contributing neurons (Fig 4E) |
| `\statFigFourPopR` | `$r = 0.518$` | 0.5181550035619307 | notebook | Spearman correlation of RF vs trial-averaged preferred depth (Fig 4E) |
| `\statFigFourPopPval` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap p-value over mice and sessions of RF vs trial-averaged preferred depth correlation (Fig 4E) |
| `\statFigFourRFDistNeurons` | `16,974` | 16974 | notebook | Depth-tuned neurons with significant RFs in pairwise distance analysis (Fig 4I-K) |
| `\statFigFourRFDistSessions` | `84` | 84 | notebook | Sessions in pairwise distance analysis (Fig 4I-K) |
| `\statFigFourRFDistMice` | `7` | 7 | notebook | Mice in pairwise distance analysis (Fig 4I-K) |
| `\statFigFourRFDistPairs` | `6,536,536` | 6536536 | notebook | Neuron pairs more than 10 um apart, within the binned range (Fig 4I-K) |

## Supplementary Figures & Methods: Controls & Experimental Specs

Source notebook: `figsupp10_gratings.ipynb` (notebook, generated 2026-11-18T13:17:31)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statRevGratNeurons` | `3,012` | 3012 | notebook | iscell neurons in the 6 grating sessions |
| `\statRevGratSessions` | `6` | 6 | notebook | Sessions with drifting gratings |
| `\statRevGratMice` | `2` | 2 | notebook | Mice with drifting gratings |
| `\statRevGratDepthNeurons` | `693` | 693 | notebook | Depth-selective neurons |
| `\statRevGratRsofThreshold` | `0.0015` | 0.0015457551494470478 | notebook | RS/OF held-out R² threshold of figure 2 (95th percentile of the empirical null, iscell ROIs of all sessions) |
| `\statRevGratRsofNeurons` | `501` | 501 | notebook | RS/OF-tuned neurons (figure 2 threshold) in the grating sessions |
| `\statRevGratPctDepth` | `23\%` | 23.007968127490038 | notebook | Percentage depth selective |
| `\statRevGratSftfNeurons` | `1,442` | 1442 | notebook | SF/TF-tuned neurons, cross-validated |
| `\statRevGratPctSftf` | `48\%` | 47.875166002656044 | notebook | Percentage SF/TF tuned |
| `\statRevGratOtherSftfNeurons` | `1,052` | 1052 | notebook | SF/TF-tuned neurons that are not depth selective (Fig S10E) |
| `\statRevGratBothN` | `390` | 390 | notebook | Depth-selective and SF/TF-tuned neurons |
| `\statRevGratPctBoth` | `13\%` | 12.94820717131474 | notebook | Percentage depth selective and SF/TF tuned |
| `\statRevGratBothExpectedN` | `345` | 345.1645308608199 | notebook | Depth selective and SF/TF tuned expected if independent, computed per session and summed |
| `\statRevGratPctBothExpected` | `11\%` | 11.459645778911684 | notebook | Percentage both expected if independent, computed per session |
| `\statRevGratOverlapOR` | `1.43` | 1.4322701962557216 | notebook | Mantel-Haenszel pooled odds ratio over sessions, depth selective x SF/TF tuned |
| `\statRevGratOverlapP` | `$p < 0.0001$` | 6.173630516681516e-05 | notebook | Mantel-Haenszel test of the pooled odds ratio over sessions |
| `\statRevGratSpeedDepthN` | `390` | 390 | notebook | Neurons, preferred grating speed vs preferred depth (G) |
| `\statRevGratSpeedDepthRho` | `-0.16` | -0.16452332247348567 | notebook | Spearman rho, preferred grating speed vs preferred depth (G) |
| `\statRevGratSpeedDepthP` | `$p = 0.0069$` | 0.0069 | notebook | Hierarchical bootstrap (sessions) p, preferred grating speed vs preferred depth (G) |
| `\statRevGratSpeedDepthPHolm` | `$p = 0.0276$` | 0.0276 | notebook | Holm-corrected p over the 5 pairs, preferred grating speed vs preferred depth (G) |
| `\statRevGratTfDepthN` | `390` | 390 | notebook | Neurons, preferred TF vs preferred depth (H) |
| `\statRevGratTfDepthRho` | `0.06` | 0.05987831945821009 | notebook | Spearman rho, preferred TF vs preferred depth (H) |
| `\statRevGratTfDepthP` | `$p = 0.566$` | 0.5664 | notebook | Hierarchical bootstrap (sessions) p, preferred TF vs preferred depth (H) |
| `\statRevGratTfDepthPHolm` | `$p = 1$` | 1.0 | notebook | Holm-corrected p over the 5 pairs, preferred TF vs preferred depth (H) |
| `\statRevGratSfDepthN` | `390` | 390 | notebook | Neurons, preferred SF vs preferred depth (I) |
| `\statRevGratSfDepthRho` | `0.36` | 0.35759638119038867 | notebook | Spearman rho, preferred SF vs preferred depth (I) |
| `\statRevGratSfDepthP` | `$p = 0.0097$` | 0.0097 | notebook | Hierarchical bootstrap (sessions) p, preferred SF vs preferred depth (I) |
| `\statRevGratSfDepthPHolm` | `$p = 0.0291$` | 0.0291 | notebook | Holm-corrected p over the 5 pairs, preferred SF vs preferred depth (I) |
| `\statRevGratSfOfN` | `333` | 333 | notebook | Neurons, preferred SF vs preferred optic flow (J) |
| `\statRevGratSfOfRho` | `-0.41` | -0.4066807464295328 | notebook | Spearman rho, preferred SF vs preferred optic flow (J) |
| `\statRevGratSfOfP` | `$p = 0.0012$` | 0.0012 | notebook | Hierarchical bootstrap (sessions) p, preferred SF vs preferred optic flow (J) |
| `\statRevGratSfOfPHolm` | `$p = 0.006$` | 0.005999999999999999 | notebook | Holm-corrected p over the 5 pairs, preferred SF vs preferred optic flow (J) |
| `\statRevGratSfRsN` | `333` | 333 | notebook | Neurons, preferred SF vs preferred running speed (not shown) |
| `\statRevGratSfRsRho` | `-0.13` | -0.1328735113133372 | notebook | Spearman rho, preferred SF vs preferred running speed (not shown) |
| `\statRevGratSfRsP` | `$p = 0.581$` | 0.5807 | notebook | Hierarchical bootstrap (sessions) p, preferred SF vs preferred running speed (not shown) |
| `\statRevGratSfRsPHolm` | `$p = 1$` | 1.0 | notebook | Holm-corrected p over the 5 pairs, preferred SF vs preferred running speed (not shown) |
| `\statRevGratDsiMedianDepth` | `0.14` | 0.14493252901840448 | notebook | Median implied DSI, SF/TF-tuned depth-selective neurons (E) |
| `\statRevGratDsiMedianOther` | `0.19` | 0.18526940986028534 | notebook | Median implied DSI, SF/TF-tuned other neurons (E) |
| `\statRevGratDsiDiff` | `0.008` | 0.008292042151438667 | notebook | Implied DSI, depth selective minus other: difference of the medians within each session, mean over sessions weighted by their number of cells (E) |
| `\statRevGratDsiP` | `$p = 0.725$` | 0.7250637468126594 | notebook | Permutation p of the within-session DSI difference, depth labels permuted within sessions (20,000 permutations) (E) |
| `\statRevGratDirTunedN` | `130` | 130 | notebook | Depth-selective neurons with implied DSI > 0.3 (F) |
| `\statRevGratDirTunedOtherN` | `393` | 393 | notebook | Other neurons with implied DSI > 0.3 (F) |
| `\statRevGratDirP` | `$p = 0.0561$` | 0.05611746208998853 | notebook | chi2 p, preferred drift direction (8 bins), depth selective vs other (F) |
| `\statRevGratSpeedCurvesTfN` | `218` | 218 | notebook | Depth-selective neurons, population TF curves per running-speed bin (M, O) |
| `\statRevGratSpeedCurvesTfSessions` | `6` | 6 | notebook | Sessions, population TF curves per running-speed bin (M, O) |
| `\statRevGratSpeedCurvesTfMice` | `2` | 2 | notebook | Mice, population TF curves per running-speed bin (M, O) |
| `\statRevGratSpeedCurvesSfN` | `342` | 342 | notebook | Depth-selective neurons, population SF curves per running-speed bin (N, P) |
| `\statRevGratSpeedCurvesSfSessions` | `6` | 6 | notebook | Sessions, population SF curves per running-speed bin (N, P) |
| `\statRevGratSpeedCurvesSfMice` | `2` | 2 | notebook | Mice, population SF curves per running-speed bin (N, P) |
| `\statRevGratSfShiftOtherMedian` | `-0.02` | -0.016338236190125206 | notebook | Median SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftOtherCiLow` | `-0.04` | -0.03535350168148298 | notebook | 95% CI low, hierarchical bootstrap (sessions), SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftOtherCiHigh` | `0.00` | 0.0038495423725570664 | notebook | 95% CI high, hierarchical bootstrap (sessions), SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftOtherPZero` | `$p = 0.124$` | 0.1244 | notebook | Hierarchical bootstrap (sessions) p vs 0, SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftOtherPOne` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions) p vs 1 (shift proportional to running speed), SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftOtherN` | `918` | 918 | notebook | Neurons, SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftDepthMedian` | `0.00` | 0.0004167616647319094 | notebook | Median SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratSfShiftDepthCiLow` | `-0.03` | -0.025369193804987273 | notebook | 95% CI low, hierarchical bootstrap (sessions), SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratSfShiftDepthCiHigh` | `0.04` | 0.041613010167198386 | notebook | 95% CI high, hierarchical bootstrap (sessions), SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratSfShiftDepthPZero` | `$p = 0.975$` | 0.9753 | notebook | Hierarchical bootstrap (sessions) p vs 0, SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratSfShiftDepthPOne` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions) p vs 1 (shift proportional to running speed), SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratSfShiftDepthN` | `342` | 342 | notebook | Neurons, SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratTfShiftOtherMedian` | `0.08` | 0.08468240946606193 | notebook | Median TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftOtherCiLow` | `0.03` | 0.03042898484279813 | notebook | 95% CI low, hierarchical bootstrap (sessions), TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftOtherCiHigh` | `0.13` | 0.13327092809973537 | notebook | 95% CI high, hierarchical bootstrap (sessions), TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftOtherPZero` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions) p vs 0, TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftOtherPOne` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions) p vs 1 (shift proportional to running speed), TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftOtherN` | `623` | 623 | notebook | Neurons, TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftDepthMedian` | `0.13` | 0.13138956350946196 | notebook | Median TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |
| `\statRevGratTfShiftDepthCiLow` | `0.06` | 0.05869926311289261 | notebook | 95% CI low, hierarchical bootstrap (sessions), TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |
| `\statRevGratTfShiftDepthCiHigh` | `0.20` | 0.2036583801344248 | notebook | 95% CI high, hierarchical bootstrap (sessions), TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |
| `\statRevGratTfShiftDepthPZero` | `$p = 0.001$` | 0.001 | notebook | Hierarchical bootstrap (sessions) p vs 0, TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |
| `\statRevGratTfShiftDepthPOne` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions) p vs 1 (shift proportional to running speed), TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |
| `\statRevGratTfShiftDepthN` | `218` | 218 | notebook | Neurons, TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |

Source notebook: `figsupp1_vis_stim_sync.ipynb` (notebook, generated 2026-11-18T10:06:56)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppDisplayLag` | `$26.4 \pm 0.1~\mathrm{ms}$` | 26.44813839794971 | notebook | Average display lag between wheel movement and monitor update (5-colour photodiode cohort) |
| `\statSuppFrameRate` | `$127 \pm 2~\mathrm{Hz}$` | 127.03871492644178 | notebook | Average effective display refresh rate across sessions (2-colour photodiode cohort) |
| `\statSuppFrameTargetPct` | `$91.5 \pm 0.9\%$` | 91.46000966969683 | notebook | Percentage of frames displayed at full nominal 144 Hz rate (2-colour photodiode cohort) |

Source notebook: `figsupp2_speed.ipynb` (notebook, generated 2026-11-18T10:07:27)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppEyeSessions` | `16` | 16 | notebook | Sessions with pupil/gaze tracking in Fig S2 |
| `\statSuppEyeMice` | `2` | 2 | notebook | Mice with pupil/gaze tracking in Fig S2 |

Source notebook: `figsupp3_depth_pop.ipynb` (notebook, generated 2026-11-18T10:09:30)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppDepthPopSixfMice` | `6` | 6 | notebook | GCaMP6f mice in Fig S3J |
| `\statSuppDepthPopSixfSessions` | `70` | 70 | notebook | GCaMP6f sessions in Fig S3J |
| `\statSuppDepthPopSixfMedianPctDepthTuned` | `24.6\%` | 24.592213531823337 | notebook | Median across GCaMP6f sessions of the percentage of depth-tuned neurons (Fig S3J) |
| `\statSuppDepthPopSixsMice` | `1` | 1 | notebook | GCaMP6s mice in Fig S3J |
| `\statSuppDepthPopSixsSessions` | `14` | 14 | notebook | GCaMP6s sessions in Fig S3J |
| `\statSuppDepthPopSixsMedianPctDepthTuned` | `80.3\%` | 80.25822204351573 | notebook | Median across GCaMP6s sessions of the percentage of depth-tuned neurons (Fig S3J) |
| `\statSuppDepthPopFiveDepthSessions` | `25` | 25 | notebook | Sessions with 5 virtual depths in Fig S3K |
| `\statSuppDepthPopFiveDepthMice` | `2` | 2 | notebook | Mice with 5 virtual depths in Fig S3K |
| `\statSuppDepthPopFiveDepthNeurons` | `19,762` | 19762 | notebook | Depth-tuned neurons from 5-depth sessions in Fig S3K |
| `\statSuppDepthPopFiveDepthMedianPrefDepth` | `40.9` | 40.909627113949725 | notebook | Median preferred depth (cm) of depth-tuned neurons, 5-depth sessions (Fig S3K) |
| `\statSuppDepthPopFiveDepthPrefDepthIQR` | `18.7--99.6` | 18.656769490288298-99.58611036461171 | notebook | Interquartile range of preferred depth (cm), 5-depth sessions (Fig S3K) |
| `\statSuppDepthPopEightDepthSessions` | `59` | 59 | notebook | Sessions with 8 virtual depths in Fig S3L |
| `\statSuppDepthPopEightDepthMice` | `5` | 5 | notebook | Mice with 8 virtual depths in Fig S3L |
| `\statSuppDepthPopEightDepthNeurons` | `7,365` | 7365 | notebook | Depth-tuned neurons from 8-depth sessions in Fig S3L |
| `\statSuppDepthPopEightDepthMedianPrefDepth` | `51.1` | 51.08802540847145 | notebook | Median preferred depth (cm) of depth-tuned neurons, 8-depth sessions (Fig S3L) |
| `\statSuppDepthPopEightDepthPrefDepthIQR` | `11.8--239.5` | 11.764208272478564-239.54208863896528 | notebook | Interquartile range of preferred depth (cm), 8-depth sessions (Fig S3L) |
| `\statSuppDepthPopKsStat` | `$D = 0.160$` | 0.15981412343891632 | notebook | KS statistic, log preferred depth of 5- vs 8-depth sessions (Fig S3K-L) |
| `\statSuppDepthPopKsPval` | `$p < 0.0001$` | 3.59785207596945e-120 | notebook | KS test p-value, log preferred depth of 5- vs 8-depth sessions (Fig S3K-L) |

Source notebook: `figsupp4_size_control.ipynb` (notebook, generated 2026-11-27T11:21:36)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppSizeControlNeurons` | `314` | 314 | notebook | Neurons tested across sphere sizes (5, 10, 20 deg) in Fig S3 |
| `\statSuppSizeControlSessions` | `3` | 3 | notebook | Sessions for stimulus size invariance experiment |
| `\statSuppSizeControlMice` | `2` | 2 | notebook | Mice tested for stimulus size invariance |
| `\statSuppSizeControlRatioFiveTen` | `1.05` | 1.0520057180209808 | notebook | Preferred depth median ratio: 5 vs 10 deg spheres |
| `\statSuppSizeControlRatioPvalFiveTen` | `$p_{ratio} = 0.448$` | 0.4484 | notebook | Hierarchical bootstrap (sessions, neurons) p-value for ratio: 5 vs 10 deg spheres |
| `\statSuppSizeControlCorrRFiveTen` | `$r = 0.769$` | 0.7685199631136754 | notebook | Spearman correlation r: 5 vs 10 deg spheres |
| `\statSuppSizeControlCorrPvalFiveTen` | `$p_{correlation} < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions, neurons) Spearman correlation p-value: 5 vs 10 deg spheres |
| `\statSuppSizeControlRatioFiveTwenty` | `1.00` | 0.9999999998197141 | notebook | Preferred depth median ratio: 5 vs 20 deg spheres |
| `\statSuppSizeControlRatioPvalFiveTwenty` | `$p_{ratio} = 0.778$` | 0.7779 | notebook | Hierarchical bootstrap (sessions, neurons) p-value for ratio: 5 vs 20 deg spheres |
| `\statSuppSizeControlCorrRFiveTwenty` | `$r = 0.754$` | 0.7543691238996617 | notebook | Spearman correlation r: 5 vs 20 deg spheres |
| `\statSuppSizeControlCorrPvalFiveTwenty` | `$p_{correlation} < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions, neurons) Spearman correlation p-value: 5 vs 20 deg spheres |
| `\statSuppSizeControlRatioTenTwenty` | `1.00` | 0.99682570846561 | notebook | Preferred depth median ratio: 10 vs 20 deg spheres |
| `\statSuppSizeControlRatioPvalTenTwenty` | `$p_{ratio} = 0.872$` | 0.8721 | notebook | Hierarchical bootstrap (sessions, neurons) p-value for ratio: 10 vs 20 deg spheres |
| `\statSuppSizeControlCorrRTenTwenty` | `$r = 0.766$` | 0.7659021899666625 | notebook | Spearman correlation r: 10 vs 20 deg spheres |
| `\statSuppSizeControlCorrPvalTenTwenty` | `$p_{correlation} < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions, neurons) Spearman correlation p-value: 10 vs 20 deg spheres |

Source notebook: `figsupp5_rsof.ipynb` (notebook, generated 2026-11-18T13:18:24)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppRSOFCorrOFDepthR` | `$r = -0.595$` | -0.5947648086725792 | notebook | Correlation between preferred depth and optic flow speed (Fig S5I) |
| `\statSuppRSOFCorrOFDepthPval` | `$p < 0.0001$` | 0.0 | notebook | P-value of correlation between preferred depth and optic flow speed |
| `\statSuppRSOFCorrRSDepthAllR` | `$r = -0.056$` | -0.055584477357071276 | notebook | Correlation between preferred depth and running speed for all neurons (Fig S5J) |
| `\statSuppRSOFCorrRSDepthAllPval` | `$p = 0.557$` | 0.5573 | notebook | P-value of correlation between preferred depth and running speed for all neurons |
| `\statSuppRSOFCorrRSDepthBinOneR` | `$r = 0.506$` | 0.5057541777608879 | notebook | Correlation between preferred depth and running speed (OF 1-10 deg/s) |
| `\statSuppRSOFCorrRSDepthBinOnePval` | `$p < 0.0001$` | 0.0 | notebook | P-value of correlation (OF 1-10 deg/s) |
| `\statSuppRSOFCorrRSDepthBinTwoR` | `$r = 0.396$` | 0.39553368232649366 | notebook | Correlation between preferred depth and running speed (OF 10-100 deg/s) |
| `\statSuppRSOFCorrRSDepthBinTwoPval` | `$p < 0.0001$` | 0.0 | notebook | P-value of correlation (OF 10-100 deg/s) |
| `\statSuppRSOFCorrRSDepthBinThreeR` | `$r = 0.361$` | 0.3606019098035661 | notebook | Correlation between preferred depth and running speed (OF 100-1000 deg/s) |
| `\statSuppRSOFCorrRSDepthBinThreePval` | `$p < 0.0001$` | 0.0 | notebook | P-value of correlation (OF 100-1000 deg/s) |

Source notebook: `figsupp6_openloop.ipynb` (notebook, generated 2026-11-27T13:29:24)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppOpenloopRSCorrFiveDepthsMean` | `$r = -0.02$` | -0.02283104210494775 | notebook | Mean across sessions of the Pearson r between actual and virtual running speed, open-loop sessions with 5 virtual depths (Fig S6C) |
| `\statSuppOpenloopRSCorrFiveDepthsRange` | `$-0.26$ to $0.11$` | [-0.2573982991575298, 0.1085856205736677] | notebook | Range across sessions of the Pearson r between actual and virtual running speed, open-loop sessions with 5 virtual depths (Fig S6C) |
| `\statSuppOpenloopRSCorrFiveDepthsSessions` | `7` | 7 | notebook | Number of open-loop sessions with 5 virtual depths (Fig S6C) |
| `\statSuppOpenloopRSCorrFiveDepthsMice` | `2` | 2 | notebook | Number of mice with open-loop sessions with 5 virtual depths (Fig S6C) |
| `\statSuppOpenloopRSCorrEightDepthsMean` | `$r = 0.01$` | 0.014247784057185268 | notebook | Mean across sessions of the Pearson r between actual and virtual running speed, open-loop sessions with 8 virtual depths (Fig S6D) |
| `\statSuppOpenloopRSCorrEightDepthsRange` | `$-0.17$ to $0.17$` | [-0.1690714551848407, 0.1655519939343435] | notebook | Range across sessions of the Pearson r between actual and virtual running speed, open-loop sessions with 8 virtual depths (Fig S6D) |
| `\statSuppOpenloopRSCorrEightDepthsSessions` | `29` | 29 | notebook | Number of open-loop sessions with 8 virtual depths (Fig S6D) |
| `\statSuppOpenloopRSCorrEightDepthsMice` | `5` | 5 | notebook | Number of mice with open-loop sessions with 8 virtual depths (Fig S6D) |

Source notebook: `figsupp7_simulation_control.ipynb` (notebook, generated 2026-11-18T13:19:27)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppSimulFreeNeurons` | `326` | 326 | notebook | Free locomotion simulated neurons (Fig S7C) |
| `\statSuppSimulFreeElongatedRatio` | `306/326` | 306/326 | notebook | Free locomotion simulated neurons with elongation > 1.4 ratio |
| `\statSuppSimulFreeElongatedPct` | `94\%` | 93.86503067484662 | notebook | Free locomotion simulated neurons with elongation > 1.4 percentage |
| `\statSuppSimulMotorNeurons` | `227` | 227 | notebook | Motorized wheel simulated neurons (Fig S7D) |
| `\statSuppSimulMotorElongatedRatio` | `22/227` | 22/227 | notebook | Motorized wheel simulated neurons with elongation > 1.4 ratio |
| `\statSuppSimulMotorElongatedPct` | `10\%` | 9.691629955947137 | notebook | Motorized wheel simulated neurons with elongation > 1.4 percentage |
| `\statSuppSimulSessions` | `4` | 4 | notebook | Sessions included in simulation control (Fig S7) |
| `\statSuppSimulMice` | `4` | 4 | notebook | Mice included in simulation control (Fig S7) |

Source notebook: `figsupp8_multidepth_receptive_fields.ipynb` (notebook, generated 2026-11-18T10:17:25)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppEightRFCorrNeurons` | `1,009` | 1009 | notebook | Depth-tuned neurons with significant multi-depth RFs in the RF correlation comparison (Fig S8D) |
| `\statSuppEightRFCorrSessions` | `5` | 5 | notebook | Number of multi-depth sessions in the RF correlation comparison (Fig S8D) |
| `\statSuppEightRFCorrMice` | `4` | 4 | notebook | Number of mice in the RF correlation comparison (Fig S8D) |
| `\statSuppEightRFCorrMedianContra` | `$r = 0.334$` | 0.33399676894859875 | notebook | Median Pearson r between single- and multi-depth contralateral RF volumes (Fig S8D) |
| `\statSuppEightRFCorrMedianIpsi` | `$r = 0.031$` | 0.030534735341280744 | notebook | Median Pearson r between single- and multi-depth ipsilateral RF volumes (Fig S8D) |
| `\statSuppEightRFCorrPval` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap p-value over mice and sessions, contralateral vs ipsilateral RF correlations (Fig S8D) |
| `\statSuppEightSigRFSessionsSingle` | `84` | 84 | notebook | Number of single-depth sessions (Fig S8E) |
| `\statSuppEightSigRFMedianSingle` | `46.4\%` | 0.464367816091954 | notebook | Median proportion of depth-tuned neurons with significant RFs across single-depth sessions (Fig S8E) |
| `\statSuppEightSigRFSessionsMulti` | `5` | 5 | notebook | Number of multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFMedianMulti` | `44.9\%` | 0.4492307692307692 | notebook | Median proportion of depth-tuned neurons with significant RFs across multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFSessionsTotal` | `89` | 89 | notebook | Number of single- and multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFMedianTotal` | `46.2\%` | 0.46195652173913043 | notebook | Median proportion of depth-tuned neurons with significant RFs across single- and multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFMiceTotal` | `11` | 11 | notebook | Number of mice, single- and multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFNeuronsTotal` | `28,999` | 28999 | notebook | Depth-tuned neurons, single- and multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFSigNeuronsTotal` | `17,983` | 17983 | notebook | Depth-tuned neurons with significant RFs, single- and multi-depth sessions (Fig S8E) |
| `\statSuppEightPeakDepthNeurons` | `1,009` | 1009 | notebook | Depth-tuned neurons with significant multi-depth RFs in the peak depth comparison (Fig S8F) |
| `\statSuppEightPeakDepthR` | `$r = 0.561$` | 0.5606615682902318 | notebook | Spearman correlation of multi- vs single-depth RF peak depth (Fig S8F) |
| `\statSuppEightPeakDepthPval` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap p-value over mice and sessions of multi- vs single-depth RF peak depth (Fig S8F) |
| `\statSuppEightPeakDepthMedianRatio` | `0.939` | 0.9392100406025342 | notebook | Median ratio of multi- to single-depth RF peak depth (Fig S8F) |
| `\statSuppEightPeakDepthRatioIQR` | `0.669--1.506` | [0.6687090402716057, 1.5061576016632765] | notebook | Interquartile range of the multi- to single-depth RF peak depth ratio (Fig S8F) |

Source notebook: `figsupp9_v1_depth_map.ipynb` (notebook, generated 2026-11-18T13:19:39)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppNineRFNeuronsTotal` | `16,974` | 16974 | notebook | Total depth-selective neurons with significant receptive fields |
| `\statSuppNineRFSessionsTotal` | `84` | 84 | notebook | Total sessions contributing to RF mapping |
| `\statSuppNineNearUncorrected` | `4,132` | 4132 | notebook | Neurons preferring near depths (<20 cm) uncorrected |
| `\statSuppNineMidUncorrected` | `8,100` | 8100 | notebook | Neurons preferring intermediate depths (20-100 cm) uncorrected |
| `\statSuppNineFarUncorrected` | `4,742` | 4742 | notebook | Neurons preferring far depths (>100 cm) uncorrected |
| `\statSuppNineNearCorrected` | `3,315` | 3315 | notebook | Neurons preferring near depths (<20 cm) corrected for viewing angle |
| `\statSuppNineMidCorrected` | `7,288` | 7288 | notebook | Neurons preferring intermediate depths (20-100 cm) corrected for viewing angle |
| `\statSuppNineFarCorrected` | `6,371` | 6371 | notebook | Neurons preferring far depths (>100 cm) corrected for viewing angle |
| `\statSuppNineGradientPvalCorrected` | `$p = 4.90e-09$` | 4.9001111528122825e-09 | notebook | Significance of 3D RF depth gradient across visual space (corrected) |
| `\statSuppNineGradientPvalUncorrected` | `$p = 0.0406$` | 0.040557886156214376 | notebook | Significance of depth gradient across visual space (uncorrected) |
| `\statSuppNineAPCorrR` | `$r = -0.140$` | -0.13975497571941636 | notebook | Correlation between preferred depth and anterior-posterior location in V1 |
| `\statSuppNineAPCorrCI` | `$[-0.227, -0.073]$` | [-0.22747305716101646, -0.0732883049497649] | notebook | 95% CI of the AP correlation, hierarchical bootstrap (mice, sessions, neurons) |
| `\statSuppNineAPCorrPval` | `$p = 0.0003$` | 0.0003 | notebook | p-value of correlation between preferred depth and anterior-posterior location in V1, two-sided hierarchical bootstrap (mice, sessions, neurons) |

Source notebook: `methods_dataset_tables.ipynb` (notebook, generated 2026-11-27T11:02:57)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statTableSOneClosedLoopNeurons` | `59,937` | 59937 | notebook | Total recorded neurons in closed loop experiments (Table S1) |
| `\statTableSOneClosedLoopMice` | `7` | 7 | notebook | Mice in closed loop experiments (Table S1) |
| `\statTableSOneClosedLoopSessions` | `84` | 84 | notebook | Imaging sessions in closed loop experiments (Table S1) |
| `\statTableSOneClosedLoopSex` | `1M, 6F` | 1M, 6F | notebook | Sex of the mice in closed loop experiments (Table S1) |
| `\statTableSOneClosedLoopIndicators` | `GCaMP6f (6), GCaMP6s (1)` | GCaMP6f (6), GCaMP6s (1) | notebook | Calcium indicators (number of mice) in closed loop experiments (Table S1) |
| `\statTableSOneSizeControlNeurons` | `1,441` | 1441 | notebook | Total recorded neurons in size control experiments (Table S1) |
| `\statTableSOneSizeControlMice` | `2` | 2 | notebook | Mice in size control experiments (Table S1) |
| `\statTableSOneSizeControlSessions` | `3` | 3 | notebook | Imaging sessions in size control experiments (Table S1) |
| `\statTableSOneSizeControlSex` | `2F` | 2F | notebook | Sex of the mice in size control experiments (Table S1) |
| `\statTableSOneSizeControlIndicators` | `GCaMP6f (2)` | GCaMP6f (2) | notebook | Calcium indicators (number of mice) in size control experiments (Table S1) |
| `\statTableSOneEyeTrackingNeurons` | `18,625` | 18625 | notebook | Total recorded neurons in eye tracking experiments (Table S1) |
| `\statTableSOneEyeTrackingMice` | `2` | 2 | notebook | Mice in eye tracking experiments (Table S1) |
| `\statTableSOneEyeTrackingSessions` | `16` | 16 | notebook | Imaging sessions in eye tracking experiments (Table S1) |
| `\statTableSOneEyeTrackingSex` | `1M, 1F` | 1M, 1F | notebook | Sex of the mice in eye tracking experiments (Table S1) |
| `\statTableSOneEyeTrackingIndicators` | `GCaMP6f (1), GCaMP6s (1)` | GCaMP6f (1), GCaMP6s (1) | notebook | Calcium indicators (number of mice) in eye tracking experiments (Table S1) |
| `\statTableSOneMotorizedNeurons` | `2,573` | 2573 | notebook | Total recorded neurons in motorized wheel experiments (Table S1) |
| `\statTableSOneMotorizedMice` | `4` | 4 | notebook | Mice in motorized wheel experiments (Table S1) |
| `\statTableSOneMotorizedSessions` | `4` | 4 | notebook | Imaging sessions in motorized wheel experiments (Table S1) |
| `\statTableSOneMotorizedSex` | `3M, 1F` | 3M, 1F | notebook | Sex of the mice in motorized wheel experiments (Table S1) |
| `\statTableSOneMotorizedIndicators` | `GCaMP6s (3), GCaMP6f (1)` | GCaMP6s (3), GCaMP6f (1) | notebook | Calcium indicators (number of mice) in motorized wheel experiments (Table S1) |
| `\statTableSOneOpenLoopNeurons` | `22,851` | 22851 | notebook | Total recorded neurons in open loop experiments (Table S1) |
| `\statTableSOneOpenLoopMice` | `7` | 7 | notebook | Mice in open loop experiments (Table S1) |
| `\statTableSOneOpenLoopSessions` | `34` | 34 | notebook | Imaging sessions in open loop experiments (Table S1) |
| `\statTableSOneOpenLoopSex` | `1M, 6F` | 1M, 6F | notebook | Sex of the mice in open loop experiments (Table S1) |
| `\statTableSOneOpenLoopIndicators` | `GCaMP6f (6), GCaMP6s (1)` | GCaMP6f (6), GCaMP6s (1) | notebook | Calcium indicators (number of mice) in open loop experiments (Table S1) |
| `\statTableSOneGratingsNeurons` | `3,012` | 3012 | notebook | Total recorded neurons in drifting gratings experiments (Table S1) |
| `\statTableSOneGratingsMice` | `2` | 2 | notebook | Mice in drifting gratings experiments (Table S1) |
| `\statTableSOneGratingsSessions` | `6` | 6 | notebook | Imaging sessions in drifting gratings experiments (Table S1) |
| `\statTableSOneGratingsSex` | `2F` | 2F | notebook | Sex of the mice in drifting gratings experiments (Table S1) |
| `\statTableSOneGratingsIndicators` | `GCaMP6f (2)` | GCaMP6f (2) | notebook | Calcium indicators (number of mice) in drifting gratings experiments (Table S1) |
| `\statTableSOneMultidayNeurons` | `11,518` | 11518 | notebook | Total recorded neurons in multi-day tracking experiments (Table S1) |
| `\statTableSOneMultidayMice` | `4` | 4 | notebook | Mice in multi-day tracking experiments (Table S1) |
| `\statTableSOneMultidaySessions` | `19` | 19 | notebook | Imaging sessions in multi-day tracking experiments (Table S1) |
| `\statTableSOneMultidaySex` | `3M, 1F` | 3M, 1F | notebook | Sex of the mice in multi-day tracking experiments (Table S1) |
| `\statTableSOneMultidayIndicators` | `GCaMP6s (3), GCaMP6f (1)` | GCaMP6s (3), GCaMP6f (1) | notebook | Calcium indicators (number of mice) in multi-day tracking experiments (Table S1) |
| `\statTableSOneMultidepthNeurons` | `3,799` | 3799 | notebook | Total recorded neurons in multi-depth RF experiments (Table S1) |
| `\statTableSOneMultidepthMice` | `4` | 4 | notebook | Mice in multi-depth RF experiments (Table S1) |
| `\statTableSOneMultidepthSessions` | `5` | 5 | notebook | Imaging sessions in multi-depth RF experiments (Table S1) |
| `\statTableSOneMultidepthSex` | `3M, 1F` | 3M, 1F | notebook | Sex of the mice in multi-depth RF experiments (Table S1) |
| `\statTableSOneMultidepthIndicators` | `GCaMP6s (3), GCaMP6f (1)` | GCaMP6s (3), GCaMP6f (1) | notebook | Calcium indicators (number of mice) in multi-depth RF experiments (Table S1) |
| `\statTableSOneTotalMice` | `12` | 12 | notebook | Total mice across all experiments (Methods, Animals) |
| `\statTableSOneTotalMiceWord` | `Twelve` | 12 | notebook | Total mice, spelled out to start the Animals sentence |
| `\statTableSOneEmxMice` | `7` | 7 | notebook | Mice of the Emx1-Cre x Ai95D line (GCaMP6f), all experiments |
| `\statTableSOneGsixsMice` | `5` | 5 | notebook | Mice of the CamKII-tTA x TRE-GCaMP6s (G6s2) line (GCaMP6s), all experiments |
| `\statTableSOneTotalRecordedNeurons` | `79,268` | 79268 | notebook | Total unique recorded neurons across all experiments (Table S1) |

---

## Usage in LaTeX (`v1_depth_map.tex`)

To cite any statistic in the LaTeX manuscript, include `\input{manuscript_stats.tex}` in the preamble,
then use the macro with empty braces to preserve following spaces:

```latex
\input{manuscript_stats.tex}

% In text:
Across the population, \statFigOnePctDepthNeurons{} of cells
(\statFigOneDepthNeurons{} of \statFigOneTotalNeurons{} neurons) exhibited significant depth selectivity...
```
