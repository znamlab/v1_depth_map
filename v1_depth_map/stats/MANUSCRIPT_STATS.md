# Manuscript Statistics Manifest (Audit Dashboard)

*Compiled from figure notebook outputs at 2026-11-30 21:54:28.*

This document is compiled directly from statistics generated inside the figure notebooks.
Because each number is written by the exact code cell that generates the corresponding figure panel,
these values cannot drift out of sync with the figures.

> ✅ All 363 values were written by a notebook run.

---

## Figure 1: Virtual Depth Selectivity & Experience Independence

Source notebook: `figure1_depth_selectivity.ipynb` (notebook, generated 2026-11-30T21:12:09)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statFigOneTotalSessions` | `84` | 84 | notebook | Total two-photon imaging sessions for virtual depth experiment |
| `\statFigOneFiveDepthSessions` | `25` | 25 | notebook | Sessions with 5 virtual depths (6 cm to 600 cm) |
| `\statFigOneEightDepthSessions` | `59` | 59 | notebook | Sessions with 8 virtual depths (5 cm to 640 cm) |
| `\statFigOneTotalMice` | `7` | 7 | notebook | Total mice recorded in layer 2/3 of V1 |
| `\statFigOneMaleMice` | `1` | 1 | notebook | Male mice recorded in layer 2/3 of V1 (Methods L527) |
| `\statFigOneFemaleMice` | `6` | 6 | notebook | Female mice recorded in layer 2/3 of V1 (Methods L527) |
| `\statFigOneTotalNeurons` | `59,937` | 59937 | notebook | Total layer 2/3 excitatory neurons recorded |
| `\statFigOneDepthNeurons` | `27,022` | 27022 | notebook | Neurons exhibiting significant depth selectivity |
| `\statFigOnePctDepthNeurons` | `45.1\%` | 45.084004871782035 | notebook | Percentage of layer 2/3 neurons with depth selectivity |
| `\statFigOneMultidayMice` | `4` | 4 | notebook | Number of mice in multiday tracking experiment |
| `\statFigOneMultidaySessions` | `19` | 19 | notebook | Number of sessions across consecutive days |
| `\statFigOneMultidayPairs` | `374` | 374 | notebook | Consecutive day neuron pairs tracked |
| `\statFigOneMultidayTrackedNeurons` | `234` | 234 | notebook | Unique neurons tracked across consecutive days |
| `\statFigOneMultidayPrefDepthR` | `$r = 0.818$` | 0.8183509512179307 | notebook | Spearman correlation of preferred depth on day N vs day N+1 (Fig 1P) |
| `\statFigOneMultidayPrefDepthPval` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap p-value over mice and sessions of day N vs day N+1 preferred depth correlation (Fig 1P) |
| `\statFigOneMultidayPrefDepthCI` | `$[0.682, 0.920]$` | [0.6824761706682114, 0.9200141236264273] | notebook | 95% CI of the day N vs day N+1 preferred depth correlation, hierarchical bootstrap (mice, sessions, pairs) (Fig 1P) |
| `\statFigOneMultidayNBoots` | `20,000` | 20000 | notebook | Hierarchical bootstrap resamples of the Fig 1P correlation |

## Figure 2: Visuomotor Integration Models & Open-Loop Replay

Source notebook: `figure2_openloop.ipynb` (notebook, generated 2026-11-30T21:20:57)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statFigTwoOpenLoopTotalDepthNeurons` | `9,824` | 9824 | notebook | Total depth-selective neurons in open-loop sessions (Methods L624) |
| `\statFigTwoOpenLoopNeurons` | `4,270` | 4270 | notebook | Depth-selective neurons compared between closed and open loop (Fig 2H-J) |
| `\statFigTwoOpenLoopSessions` | `36` | 36 | notebook | Sessions contributing to the closed vs open loop comparison (Fig 2H-J) |
| `\statFigTwoOpenLoopMice` | `7` | 7 | notebook | Mice contributing to the closed vs open loop comparison (Fig 2H-J) |
| `\statFigTwoAmpRatioMedian` | `0.99` | 0.9863128541510333 | notebook | Median ratio of peak response closed vs open loop, the triangle in Fig 2H |
| `\statFigTwoAmpRatioPval` | `$p = 0.763$` | 0.7628 | notebook | Hierarchical bootstrap p-value of peak response closed vs open loop ratio |
| `\statFigTwoAmpRatioCI` | `$[0.96, 1.23]$` | [0.9556241034265295, 1.2287323365085145] | notebook | 95% CI of the median peak response ratio closed vs open loop, hierarchical bootstrap (mice, sessions, neurons) (Fig 2H) |
| `\statFigTwoRSCorrR` | `$r = 0.483$` | 0.4825131871731453 | notebook | Correlation r of preferred running speed (closed vs open loop) |
| `\statFigTwoRSCorrPval` | `$p < 0.0001$` | 0.0 | notebook | Correlation p-value of preferred running speed (closed vs open loop) |
| `\statFigTwoRSCorrCI` | `$[0.409, 0.607]$` | [0.40897845782673586, 0.6071271124881766] | notebook | 95% CI of the preferred running speed correlation closed vs open loop, hierarchical bootstrap (mice, sessions, neurons) (Fig 2I) |
| `\statFigTwoRSRatioMedian` | `1.0297` | 1.0297485802230448 | notebook | Hierarchical bootstrap median of preferred running speed closed vs open loop ratio |
| `\statFigTwoRSRatioPval` | `$p = 0.274$` | 0.2739 | notebook | Hierarchical bootstrap p-value of preferred running speed closed vs open loop ratio |
| `\statFigTwoOFCorrR` | `$r = 0.526$` | 0.5264434193409421 | notebook | Correlation r of preferred optic flow speed (closed vs open loop) |
| `\statFigTwoOFCorrPval` | `$p < 0.0001$` | 0.0 | notebook | Correlation p-value of preferred optic flow speed (closed vs open loop) |
| `\statFigTwoOFCorrCI` | `$[0.469, 0.757]$` | [0.4693278950034159, 0.7565988755728644] | notebook | 95% CI of the preferred optic flow speed correlation closed vs open loop, hierarchical bootstrap (mice, sessions, neurons) (Fig 2J) |
| `\statFigTwoOpenLoopNBoots` | `20,000` | 20000 | notebook | Hierarchical bootstrap resamples of the closed vs open loop comparisons (Fig 2H-K) |
| `\statFigTwoDecoderTotalSessions` | `36` | 36 | notebook | Sessions for closed vs open loop SVM decoding (Fig 2K) |
| `\statFigTwoDecoderFiveDepthSessions` | `7` | 7 | notebook | Sessions with 5 depths in the decoder comparison (Fig 2K) |
| `\statFigTwoDecoderEightDepthSessions` | `29` | 29 | notebook | Sessions with 8 depths for confusion matrices (Fig 2L) |
| `\statFigTwoDecoderMice` | `7` | 7 | notebook | Mice contributing to the closed vs open loop decoder comparison (Fig 2K) |
| `\statFigTwoDecoderErrDiffMedian` | `0.34` | 0.34427494757758326 | notebook | Median across sessions of open minus closed loop decoding error, octaves (Fig 2K) |
| `\statFigTwoDecoderErrDiffCI` | `0.13--0.48` | [0.13206657689961876, 0.4841923216754611] | notebook | Hierarchical bootstrap 95% CI of the median open minus closed loop decoding error, octaves |
| `\statFigTwoDecoderErrDiffPval` | `$p = 0.0017$` | 0.0017 | notebook | Hierarchical bootstrap p-value (mice, sessions) of open minus closed loop decoding error |
| `\statFigTwoDecoderErrClosedLowerN` | `31` | 31 | notebook | Sessions with lower decoding error in closed than open loop (Fig 2K) |

Source notebook: `figure2_rsof_integration.ipynb` (notebook, generated 2026-11-30T21:13:01)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statFigTwoModelSessions` | `84` | 84 | notebook | Sessions included in model comparison analysis (Fig 2E) |
| `\statFigTwoModelNeurons` | `21,327` | 21327 | notebook | Depth-tuned neurons with at least one significant RS/OF model fit (Fig 2E) |
| `\statFigTwoClosedLoopConjunctiveNeurons` | `17,882` | 17882 | notebook | Depth-tuned neurons with significant conjunctive model fit in closed loop (Methods L621) |
| `\statFigTwoConjunctiveThreshold` | `0.0015` | 0.0015137137296309055 | notebook | Empirical null R² threshold for the 2D conjunctive model (Methods L638) |
| `\statFigTwoModelMice` | `7` | 7 | notebook | Mice contributing sessions to the model comparison (Fig 2E) |
| `\statFigTwoModelNBoots` | `20,000` | 20000 | notebook | Hierarchical bootstrap resamples (mice, sessions) of the model comparison (Fig 2E) |
| `\statFigTwoPvalRunningSpeedVsOpticFlow` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Running speed vs Optic flow: median difference -0.056, 95% CI [-0.093, -0.029], 20,000 resamples (Fig 2E) |
| `\statFigTwoDiffRunningSpeedVsOpticFlow` | `-0.056` | -0.0564728772832628 | notebook | Median bootstrap difference in the proportion of neurons best fit by Running speed minus Optic flow (Fig 2E) |
| `\statFigTwoCIRunningSpeedVsOpticFlow` | `$[-0.093, -0.029]$` | [-0.09345679012345678, -0.02930402930402931] | notebook | 95% CI of the difference in the proportion of neurons best fit by Running speed minus Optic flow (Fig 2E) |
| `\statFigTwoPvalRunningSpeedVsRsOfRatio` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Running speed vs RS/OF: median difference -0.072, 95% CI [-0.116, -0.039], 20,000 resamples (Fig 2E) |
| `\statFigTwoDiffRunningSpeedVsRsOfRatio` | `-0.072` | -0.0719104121543146 | notebook | Median bootstrap difference in the proportion of neurons best fit by Running speed minus RS/OF (Fig 2E) |
| `\statFigTwoCIRunningSpeedVsRsOfRatio` | `$[-0.116, -0.039]$` | [-0.11580428525743525, -0.0389041095890411] | notebook | 95% CI of the difference in the proportion of neurons best fit by Running speed minus RS/OF (Fig 2E) |
| `\statFigTwoPvalRunningSpeedVsAdditive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Running speed vs Additive: median difference -0.317, 95% CI [-0.372, -0.293], 20,000 resamples (Fig 2E) |
| `\statFigTwoDiffRunningSpeedVsAdditive` | `-0.317` | -0.3171028606208156 | notebook | Median bootstrap difference in the proportion of neurons best fit by Running speed minus Additive (Fig 2E) |
| `\statFigTwoCIRunningSpeedVsAdditive` | `$[-0.372, -0.293]$` | [-0.37209302325581395, -0.2930843879481175] | notebook | 95% CI of the difference in the proportion of neurons best fit by Running speed minus Additive (Fig 2E) |
| `\statFigTwoPvalRunningSpeedVsConjunctive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Running speed vs Conjunctive: median difference -0.360, 95% CI [-0.427, -0.315], 20,000 resamples (Fig 2E) |
| `\statFigTwoDiffRunningSpeedVsConjunctive` | `-0.360` | -0.3597767392704394 | notebook | Median bootstrap difference in the proportion of neurons best fit by Running speed minus Conjunctive (Fig 2E) |
| `\statFigTwoCIRunningSpeedVsConjunctive` | `$[-0.427, -0.315]$` | [-0.42742013380029087, -0.31503050471436495] | notebook | 95% CI of the difference in the proportion of neurons best fit by Running speed minus Conjunctive (Fig 2E) |
| `\statFigTwoPvalOpticFlowVsRsOfRatio` | `$p = 0.32$` | 0.3203 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Optic flow vs RS/OF: median difference -0.014, 95% CI [-0.054, 0.014], 20,000 resamples (Fig 2E) |
| `\statFigTwoDiffOpticFlowVsRsOfRatio` | `-0.014` | -0.014449224774738215 | notebook | Median bootstrap difference in the proportion of neurons best fit by Optic flow minus RS/OF (Fig 2E) |
| `\statFigTwoCIOpticFlowVsRsOfRatio` | `$[-0.054, 0.014]$` | [-0.05449035313074822, 0.01433691756272401] | notebook | 95% CI of the difference in the proportion of neurons best fit by Optic flow minus RS/OF (Fig 2E) |
| `\statFigTwoPvalOpticFlowVsAdditive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Optic flow vs Additive: median difference -0.263, 95% CI [-0.326, -0.211], 20,000 resamples (Fig 2E) |
| `\statFigTwoDiffOpticFlowVsAdditive` | `-0.263` | -0.2629189189189189 | notebook | Median bootstrap difference in the proportion of neurons best fit by Optic flow minus Additive (Fig 2E) |
| `\statFigTwoCIOpticFlowVsAdditive` | `$[-0.326, -0.211]$` | [-0.32624988141542544, -0.21082799865229138] | notebook | 95% CI of the difference in the proportion of neurons best fit by Optic flow minus Additive (Fig 2E) |
| `\statFigTwoPvalOpticFlowVsConjunctive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Optic flow vs Conjunctive: median difference -0.300, 95% CI [-0.386, -0.257], 20,000 resamples (Fig 2E) |
| `\statFigTwoDiffOpticFlowVsConjunctive` | `-0.300` | -0.30032320620555913 | notebook | Median bootstrap difference in the proportion of neurons best fit by Optic flow minus Conjunctive (Fig 2E) |
| `\statFigTwoCIOpticFlowVsConjunctive` | `$[-0.386, -0.257]$` | [-0.3860468349994039, -0.2572890025575448] | notebook | 95% CI of the difference in the proportion of neurons best fit by Optic flow minus Conjunctive (Fig 2E) |
| `\statFigTwoPvalRsOfRatioVsAdditive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by RS/OF vs Additive: median difference -0.244, 95% CI [-0.317, -0.193], 20,000 resamples (Fig 2E) |
| `\statFigTwoDiffRsOfRatioVsAdditive` | `-0.244` | -0.24388514711095358 | notebook | Median bootstrap difference in the proportion of neurons best fit by RS/OF minus Additive (Fig 2E) |
| `\statFigTwoCIRsOfRatioVsAdditive` | `$[-0.317, -0.193]$` | [-0.3171291866028708, -0.1929245283018868] | notebook | 95% CI of the difference in the proportion of neurons best fit by RS/OF minus Additive (Fig 2E) |
| `\statFigTwoPvalRsOfRatioVsConjunctive` | `$p < 0.0001$` | 5e-05 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by RS/OF vs Conjunctive: median difference -0.287, 95% CI [-0.359, -0.231], 20,000 resamples (Fig 2E) |
| `\statFigTwoDiffRsOfRatioVsConjunctive` | `-0.287` | -0.28685754604872254 | notebook | Median bootstrap difference in the proportion of neurons best fit by RS/OF minus Conjunctive (Fig 2E) |
| `\statFigTwoCIRsOfRatioVsConjunctive` | `$[-0.359, -0.231]$` | [-0.35898585142592776, -0.23116483516483516] | notebook | 95% CI of the difference in the proportion of neurons best fit by RS/OF minus Conjunctive (Fig 2E) |
| `\statFigTwoPvalAdditiveVsConjunctive` | `$p = 0.28$` | 0.2797 | notebook | Hierarchical bootstrap on the proportion of neurons best fit by Additive vs Conjunctive: median difference -0.044, 95% CI [-0.115, 0.039], 20,000 resamples (Fig 2E) |
| `\statFigTwoDiffAdditiveVsConjunctive` | `-0.044` | -0.04385049019607845 | notebook | Median bootstrap difference in the proportion of neurons best fit by Additive minus Conjunctive (Fig 2E) |
| `\statFigTwoCIAdditiveVsConjunctive` | `$[-0.115, 0.039]$` | [-0.11477987421383651, 0.038821507984636246] | notebook | 95% CI of the difference in the proportion of neurons best fit by Additive minus Conjunctive (Fig 2E) |
| `\statFigTwoModelComparisonPval` | `$p < 0.0001$` | 5e-05 | notebook | Additive and Conjunctive models outperforming isolated speed and ratio models (Fig 2E): the largest of the 6 hierarchical-bootstrap p-values that claim rests on, floored at the 1/20,000 resolution limit |

## Figure 3: Motorized Wheel & Visuomotor Gain Modulation

Source notebook: `figure3_depth_cells.ipynb` (notebook, generated 2026-11-30T21:23:19)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statFigThreeMotorizedDepthNeurons` | `227` | 227 | notebook | Depth-tuned neurons compared between free locomotion and motorized wheel (Fig 3F) |
| `\statFigThreeMotorizedDepthR` | `$r = 0.778$` | 0.7783244206774644 | notebook | Spearman correlation of preferred depth (free locomotion) vs RS/OF ratio (motorized wheel) (Fig 3F) |
| `\statFigThreeMotorizedDepthPval` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap p-value over mice and sessions of the Fig 3F correlation |
| `\statFigThreeMotorizedDepthCI` | `$[0.623, 0.862]$` | [0.6226738904062536, 0.8623162685417772] | notebook | 95% CI of the Fig 3F correlation, hierarchical bootstrap (mice, sessions, neurons) |
| `\statFigThreeMotorizedSessions` | `4` | 4 | notebook | Sessions contributing neurons to the Fig 3F correlation |
| `\statFigThreeMotorizedMice` | `4` | 4 | notebook | Mice contributing neurons to the Fig 3F correlation |
| `\statFigThreeMotorizedNBoots` | `20,000` | 20000 | notebook | Hierarchical bootstrap resamples of the Fig 3F correlation |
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

Source notebook: `figure4_receptive_fields.ipynb` (notebook, generated 2026-11-30T21:31:51)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statFigFourPopNeurons` | `1,009` | 1009 | notebook | Depth-tuned neurons with significant multi-depth RFs (Fig 4E) |
| `\statFigFourPopSessions` | `5` | 5 | notebook | Multi-depth sessions contributing neurons (Fig 4E) |
| `\statFigFourPopMice` | `4` | 4 | notebook | Mice contributing neurons (Fig 4E) |
| `\statFigFourPopR` | `$r = 0.518$` | 0.5181915514319122 | notebook | Spearman correlation of RF vs trial-averaged preferred depth (Fig 4E) |
| `\statFigFourPopPval` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap p-value over mice and sessions of RF vs trial-averaged preferred depth correlation (Fig 4E) |
| `\statFigFourPopCI` | `$[0.397, 0.648]$` | [0.39678227955026707, 0.6483224823625289] | notebook | 95% CI of the RF vs trial-averaged preferred depth correlation, hierarchical bootstrap (mice, sessions, neurons) (Fig 4E) |
| `\statFigFourPopNBoots` | `20,000` | 20000 | notebook | Hierarchical bootstrap resamples of the Fig 4E correlation |
| `\statFigFourRFDistNeurons` | `16,952` | 16952 | notebook | Depth-tuned neurons with significant RFs in pairwise distance analysis (Fig 4I-K) |
| `\statFigFourRFDistSessions` | `84` | 84 | notebook | Sessions in pairwise distance analysis (Fig 4I-K) |
| `\statFigFourRFDistMice` | `7` | 7 | notebook | Mice in pairwise distance analysis (Fig 4I-K) |
| `\statFigFourRFDistPairs` | `6,516,289` | 6516289 | notebook | Neuron pairs more than 10 um apart, within the binned range (Fig 4I-K) |

## Supplementary Figures & Methods: Controls & Experimental Specs

Source notebook: `figsupp10_gratings.ipynb` (notebook, generated 2026-11-30T21:54:07)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statRevGratNeurons` | `3,012` | 3012 | notebook | iscell neurons in the 6 grating sessions |
| `\statRevGratSessions` | `6` | 6 | notebook | Sessions with drifting gratings |
| `\statRevGratMice` | `2` | 2 | notebook | Mice with drifting gratings |
| `\statRevGratDepthNeurons` | `693` | 693 | notebook | Depth-selective neurons |
| `\statRevGratRsofThreshold` | `0.0015` | 0.0015137137296309055 | notebook | RS/OF held-out R² threshold of figure 2 (95th percentile of the empirical null, iscell ROIs of all sessions) |
| `\statRevGratRsofNeurons` | `506` | 506 | notebook | RS/OF-tuned neurons (figure 2 threshold) in the grating sessions |
| `\statRevGratPctDepth` | `23\%` | 23.007968127490038 | notebook | Percentage depth selective |
| `\statRevGratSftfNeurons` | `1,429` | 1429 | notebook | SF/TF-tuned neurons, cross-validated |
| `\statRevGratPctSftf` | `47\%` | 47.443559096945556 | notebook | Percentage SF/TF tuned |
| `\statRevGratOtherSftfNeurons` | `1,039` | 1039 | notebook | SF/TF-tuned neurons that are not depth selective (Fig S10E) |
| `\statRevGratBothN` | `390` | 390 | notebook | Depth-selective and SF/TF-tuned neurons |
| `\statRevGratPctBoth` | `13\%` | 12.94820717131474 | notebook | Percentage depth selective and SF/TF tuned |
| `\statRevGratBothExpectedN` | `342` | 342.41516005127994 | notebook | Depth selective and SF/TF tuned expected if independent, computed per session and summed |
| `\statRevGratPctBothExpected` | `11\%` | 11.368365207545814 | notebook | Percentage both expected if independent, computed per session |
| `\statRevGratOverlapOR` | `1.46` | 1.4625013199751562 | notebook | Mantel-Haenszel pooled odds ratio over sessions, depth selective x SF/TF tuned |
| `\statRevGratOverlapP` | `$p < 0.0001$` | 2.1469493615811075e-05 | notebook | Mantel-Haenszel test of the pooled odds ratio over sessions |
| `\statRevGratOverlapChiSq` | `18.05` | 18.05428459760216 | notebook | Mantel-Haenszel chi2 statistic (1 df) of the pooled odds ratio over sessions (D) |
| `\statRevGratCorrNBoots` | `20,000` | 20000 | notebook | Hierarchical bootstrap resamples (sessions, neurons) of the correlations (G-J) and preference shifts (M-P) |
| `\statRevGratDsiNPerm` | `20,000` | 20000 | notebook | Permutations of the depth labels within sessions, DSI test (E) |
| `\statRevGratSpeedDepthN` | `390` | 390 | notebook | Neurons, preferred grating speed vs preferred depth (G) |
| `\statRevGratSpeedDepthRho` | `-0.16` | -0.1583636631787665 | notebook | Spearman rho, preferred grating speed vs preferred depth (G) |
| `\statRevGratSpeedDepthP` | `$p = 0.0098$` | 0.0098 | notebook | Hierarchical bootstrap (sessions) p, preferred grating speed vs preferred depth (G) |
| `\statRevGratSpeedDepthCI` | `$[-0.29, -0.04]$` | [-0.2862323149080117, -0.04307724407815234] | notebook | 95% CI of Spearman rho, hierarchical bootstrap (sessions, neurons), preferred grating speed vs preferred depth (G) |
| `\statRevGratSpeedDepthPHolm` | `$p = 0.0324$` | 0.0324 | notebook | Holm-corrected p over the 5 pairs, preferred grating speed vs preferred depth (G) |
| `\statRevGratTfDepthN` | `390` | 390 | notebook | Neurons, preferred TF vs preferred depth (H) |
| `\statRevGratTfDepthRho` | `0.06` | 0.05942445635505408 | notebook | Spearman rho, preferred TF vs preferred depth (H) |
| `\statRevGratTfDepthP` | `$p = 0.538$` | 0.5383 | notebook | Hierarchical bootstrap (sessions) p, preferred TF vs preferred depth (H) |
| `\statRevGratTfDepthCI` | `$[-0.14, 0.18]$` | [-0.13740175441503738, 0.17775120123313953] | notebook | 95% CI of Spearman rho, hierarchical bootstrap (sessions, neurons), preferred TF vs preferred depth (H) |
| `\statRevGratTfDepthPHolm` | `$p = 1$` | 1.0 | notebook | Holm-corrected p over the 5 pairs, preferred TF vs preferred depth (H) |
| `\statRevGratSfDepthN` | `390` | 390 | notebook | Neurons, preferred SF vs preferred depth (I) |
| `\statRevGratSfDepthRho` | `0.35` | 0.35117482526565175 | notebook | Spearman rho, preferred SF vs preferred depth (I) |
| `\statRevGratSfDepthP` | `$p = 0.0081$` | 0.0081 | notebook | Hierarchical bootstrap (sessions) p, preferred SF vs preferred depth (I) |
| `\statRevGratSfDepthCI` | `$[0.13, 0.45]$` | [0.1324126951361036, 0.45346235716782074] | notebook | 95% CI of Spearman rho, hierarchical bootstrap (sessions, neurons), preferred SF vs preferred depth (I) |
| `\statRevGratSfDepthPHolm` | `$p = 0.0324$` | 0.0324 | notebook | Holm-corrected p over the 5 pairs, preferred SF vs preferred depth (I) |
| `\statRevGratSfOfN` | `334` | 334 | notebook | Neurons, preferred SF vs preferred optic flow (J) |
| `\statRevGratSfOfRho` | `-0.40` | -0.3965378502009479 | notebook | Spearman rho, preferred SF vs preferred optic flow (J) |
| `\statRevGratSfOfP` | `$p = 0.001$` | 0.001 | notebook | Hierarchical bootstrap (sessions) p, preferred SF vs preferred optic flow (J) |
| `\statRevGratSfOfCI` | `$[-0.52, -0.18]$` | [-0.5193901096318836, -0.17897208976532894] | notebook | 95% CI of Spearman rho, hierarchical bootstrap (sessions, neurons), preferred SF vs preferred optic flow (J) |
| `\statRevGratSfOfPHolm` | `$p = 0.005$` | 0.005 | notebook | Holm-corrected p over the 5 pairs, preferred SF vs preferred optic flow (J) |
| `\statRevGratSfRsN` | `334` | 334 | notebook | Neurons, preferred SF vs preferred running speed (not shown) |
| `\statRevGratSfRsRho` | `-0.12` | -0.1210195131914939 | notebook | Spearman rho, preferred SF vs preferred running speed (not shown) |
| `\statRevGratSfRsP` | `$p = 0.608$` | 0.6075 | notebook | Hierarchical bootstrap (sessions) p, preferred SF vs preferred running speed (not shown) |
| `\statRevGratSfRsCI` | `$[-0.41, 0.21]$` | [-0.41329930120515423, 0.20577489793052303] | notebook | 95% CI of Spearman rho, hierarchical bootstrap (sessions, neurons), preferred SF vs preferred running speed (not shown) |
| `\statRevGratSfRsPHolm` | `$p = 1$` | 1.0 | notebook | Holm-corrected p over the 5 pairs, preferred SF vs preferred running speed (not shown) |
| `\statRevGratDsiMedianDepth` | `0.14` | 0.142668720159836 | notebook | Median implied DSI, SF/TF-tuned depth-selective neurons (E) |
| `\statRevGratDsiMedianOther` | `0.19` | 0.18675744533203636 | notebook | Median implied DSI, SF/TF-tuned other neurons (E) |
| `\statRevGratDsiDiff` | `0.002` | 0.0023066208386565605 | notebook | Implied DSI, depth selective minus other: difference of the medians within each session, mean over sessions weighted by their number of cells (E) |
| `\statRevGratDsiP` | `$p = 0.922$` | 0.9216039198040098 | notebook | Permutation p of the within-session DSI difference, depth labels permuted within sessions (20,000 permutations) (E) |
| `\statRevGratDirTunedN` | `120` | 120 | notebook | Depth-selective neurons with implied DSI > 0.33 (F) |
| `\statRevGratDirTunedOtherN` | `359` | 359 | notebook | Other neurons with implied DSI > 0.33 (F) |
| `\statRevGratDirChiSq` | `15.20` | 15.20003085137759 | notebook | chi2 statistic (7 df), preferred drift direction (8 bins), depth selective vs other (F) |
| `\statRevGratDirCramersV` | `0.18` | 0.17813714106227393 | notebook | Cramér's V of the preferred drift direction (8 bins) x depth selective vs other table (F) |
| `\statRevGratDirDf` | `7` | 7 | notebook | Degrees of freedom of the preferred drift direction chi2 test (F) |
| `\statRevGratDirP` | `$p = 0.0335$` | 0.0335190967334203 | notebook | chi2 p, preferred drift direction (8 bins), depth selective vs other (F) |
| `\statRevGratSpeedCurvesTfN` | `220` | 220 | notebook | Depth-selective neurons, population TF curves per running-speed bin (M, O) |
| `\statRevGratSpeedCurvesTfSessions` | `6` | 6 | notebook | Sessions, population TF curves per running-speed bin (M, O) |
| `\statRevGratSpeedCurvesTfMice` | `2` | 2 | notebook | Mice, population TF curves per running-speed bin (M, O) |
| `\statRevGratSpeedCurvesSfN` | `341` | 341 | notebook | Depth-selective neurons, population SF curves per running-speed bin (N, P) |
| `\statRevGratSpeedCurvesSfSessions` | `6` | 6 | notebook | Sessions, population SF curves per running-speed bin (N, P) |
| `\statRevGratSpeedCurvesSfMice` | `2` | 2 | notebook | Mice, population SF curves per running-speed bin (N, P) |
| `\statRevGratSfShiftOtherMedian` | `-0.02` | -0.017477697942075866 | notebook | Median SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftOtherCiLow` | `-0.04` | -0.03626052006524909 | notebook | 95% CI low, hierarchical bootstrap (sessions), SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftOtherCiHigh` | `0.00` | 0.004524602232831705 | notebook | 95% CI high, hierarchical bootstrap (sessions), SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftOtherPZero` | `$p = 0.126$` | 0.1259 | notebook | Hierarchical bootstrap (sessions) p vs 0, SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftOtherPOne` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions) p vs 1 (shift proportional to running speed), SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftOtherN` | `909` | 909 | notebook | Neurons, SF preference shift with running speed (gain_sf model slope, octave per octave), other (not depth-selective) neurons of the SF speed curves |
| `\statRevGratSfShiftDepthMedian` | `-0.00` | -0.0015934763463757418 | notebook | Median SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratSfShiftDepthCiLow` | `-0.03` | -0.026540368941620596 | notebook | 95% CI low, hierarchical bootstrap (sessions), SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratSfShiftDepthCiHigh` | `0.04` | 0.04002059515814003 | notebook | 95% CI high, hierarchical bootstrap (sessions), SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratSfShiftDepthPZero` | `$p = 0.82$` | 0.82 | notebook | Hierarchical bootstrap (sessions) p vs 0, SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratSfShiftDepthPOne` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions) p vs 1 (shift proportional to running speed), SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratSfShiftDepthN` | `341` | 341 | notebook | Neurons, SF preference shift with running speed (gain_sf model slope, octave per octave), depth-selective neurons of the SF speed curves |
| `\statRevGratTfShiftOtherMedian` | `0.09` | 0.08915865701696304 | notebook | Median TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftOtherCiLow` | `0.05` | 0.046451738352467735 | notebook | 95% CI low, hierarchical bootstrap (sessions), TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftOtherCiHigh` | `0.13` | 0.13250062970570078 | notebook | 95% CI high, hierarchical bootstrap (sessions), TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftOtherPZero` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions) p vs 0, TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftOtherPOne` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions) p vs 1 (shift proportional to running speed), TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftOtherN` | `613` | 613 | notebook | Neurons, TF preference shift with running speed (gain_tf model slope, octave per octave), other (not depth-selective) neurons of the TF speed curves |
| `\statRevGratTfShiftDepthMedian` | `0.13` | 0.13109582384790783 | notebook | Median TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |
| `\statRevGratTfShiftDepthCiLow` | `0.07` | 0.06575004934614308 | notebook | 95% CI low, hierarchical bootstrap (sessions), TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |
| `\statRevGratTfShiftDepthCiHigh` | `0.19` | 0.19363373459327507 | notebook | 95% CI high, hierarchical bootstrap (sessions), TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |
| `\statRevGratTfShiftDepthPZero` | `$p = 0.0005$` | 0.0005 | notebook | Hierarchical bootstrap (sessions) p vs 0, TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |
| `\statRevGratTfShiftDepthPOne` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap (sessions) p vs 1 (shift proportional to running speed), TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |
| `\statRevGratTfShiftDepthN` | `220` | 220 | notebook | Neurons, TF preference shift with running speed (gain_tf model slope, octave per octave), depth-selective neurons of the TF speed curves |

Source notebook: `figsupp1_vis_stim_sync.ipynb` (notebook, generated 2026-11-29T16:36:27)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppDisplayLag` | `$26.4 \pm 0.1~\mathrm{ms}$` | 26.44813839794971 | notebook | Average display lag between wheel movement and monitor update (5-colour photodiode cohort) |
| `\statSuppFrameRate` | `$127 \pm 2~\mathrm{Hz}$` | 127.03871492644178 | notebook | Average effective display refresh rate across sessions (2-colour photodiode cohort) |
| `\statSuppFrameTargetPct` | `$91.5 \pm 0.9\%$` | 91.46000966969683 | notebook | Percentage of frames displayed at full nominal 144 Hz rate (2-colour photodiode cohort) |

Source notebook: `figsupp2_speed.ipynb` (notebook, generated 2026-11-29T16:39:23)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppEyeSessions` | `16` | 16 | notebook | Sessions with pupil/gaze tracking in Fig S2 |
| `\statSuppEyeMice` | `2` | 2 | notebook | Mice with pupil/gaze tracking in Fig S2 |

Source notebook: `figsupp3_depth_pop.ipynb` (notebook, generated 2026-11-29T16:50:13)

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
| `\statSuppDepthPopFiveDepthNeurons` | `19,674` | 19674 | notebook | Depth-tuned neurons from 5-depth sessions in Fig S3K |
| `\statSuppDepthPopFiveDepthMedianPrefDepth` | `41.1` | 41.0838927991107 | notebook | Median preferred depth (cm) of depth-tuned neurons, 5-depth sessions (Fig S3K) |
| `\statSuppDepthPopFiveDepthPrefDepthIQR` | `18.4--100.6` | 18.42395175633512-100.58101336128792 | notebook | Interquartile range of preferred depth (cm), 5-depth sessions (Fig S3K) |
| `\statSuppDepthPopEightDepthSessions` | `59` | 59 | notebook | Sessions with 8 virtual depths in Fig S3L |
| `\statSuppDepthPopEightDepthMice` | `5` | 5 | notebook | Mice with 8 virtual depths in Fig S3L |
| `\statSuppDepthPopEightDepthNeurons` | `7,348` | 7348 | notebook | Depth-tuned neurons from 8-depth sessions in Fig S3L |
| `\statSuppDepthPopEightDepthMedianPrefDepth` | `51.3` | 51.349899470628316 | notebook | Median preferred depth (cm) of depth-tuned neurons, 8-depth sessions (Fig S3L) |
| `\statSuppDepthPopEightDepthPrefDepthIQR` | `11.8--242.5` | 11.760699368561037-242.48002649081562 | notebook | Interquartile range of preferred depth (cm), 8-depth sessions (Fig S3L) |
| `\statSuppDepthPopKsStat` | `$D = 0.162$` | 0.16162406120139317 | notebook | KS statistic, log preferred depth of 5- vs 8-depth sessions (Fig S3K-L) |
| `\statSuppDepthPopKsPval` | `$p < 0.0001$` | 1.4291824812937825e-122 | notebook | KS test p-value, log preferred depth of 5- vs 8-depth sessions (Fig S3K-L) |

Source notebook: `figsupp4_size_control.ipynb` (notebook, generated 2026-11-30T21:04:19)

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
| `\statSuppSizeControlRatioCIFiveTen` | `$[0.89, 1.36]$` | [0.893834333678917, 1.3554582205274037] | notebook | 95% CI of the preferred depth median ratio, hierarchical bootstrap (sessions, neurons): 5 vs 10 deg spheres |
| `\statSuppSizeControlCorrCIFiveTen` | `$[0.675, 0.837]$` | [0.6753665294830326, 0.836642394887155] | notebook | 95% CI of the Spearman correlation, hierarchical bootstrap (sessions, neurons): 5 vs 10 deg spheres |
| `\statSuppSizeControlRatioCIFiveTwenty` | `$[0.85, 1.16]$` | [0.8491330137349665, 1.1566227653274042] | notebook | 95% CI of the preferred depth median ratio, hierarchical bootstrap (sessions, neurons): 5 vs 20 deg spheres |
| `\statSuppSizeControlCorrCIFiveTwenty` | `$[0.666, 0.810]$` | [0.665883295269645, 0.8097551380805242] | notebook | 95% CI of the Spearman correlation, hierarchical bootstrap (sessions, neurons): 5 vs 20 deg spheres |
| `\statSuppSizeControlRatioCITenTwenty` | `$[0.75, 1.22]$` | [0.7489381689369623, 1.2211207281331642] | notebook | 95% CI of the preferred depth median ratio, hierarchical bootstrap (sessions, neurons): 10 vs 20 deg spheres |
| `\statSuppSizeControlCorrCITenTwenty` | `$[0.633, 0.866]$` | [0.6331784282674896, 0.8663649242718355] | notebook | 95% CI of the Spearman correlation, hierarchical bootstrap (sessions, neurons): 10 vs 20 deg spheres |
| `\statSuppSizeControlNBoots` | `20,000` | 20000 | notebook | Hierarchical bootstrap resamples (sessions, neurons) of the size control comparisons |

Source notebook: `figsupp5_rsof.ipynb` (notebook, generated 2026-11-29T17:25:03)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppRSOFCorrOFDepthR` | `$r = -0.601$` | -0.6009939607397482 | notebook | Correlation between preferred depth and optic flow speed (Fig S5I) |
| `\statSuppRSOFCorrOFDepthPval` | `$p < 0.0001$` | 0.0 | notebook | P-value of correlation between preferred depth and optic flow speed |
| `\statSuppRSOFCorrRSDepthAllR` | `$r = -0.055$` | -0.055040580142564015 | notebook | Correlation between preferred depth and running speed for all neurons (Fig S5J) |
| `\statSuppRSOFCorrRSDepthAllPval` | `$p = 0.554$` | 0.5536 | notebook | P-value of correlation between preferred depth and running speed for all neurons |
| `\statSuppRSOFCorrRSDepthBinOneR` | `$r = 0.505$` | 0.5051268014412316 | notebook | Correlation between preferred depth and running speed (OF 1-10 deg/s) |
| `\statSuppRSOFCorrRSDepthBinOnePval` | `$p < 0.0001$` | 0.0 | notebook | P-value of correlation (OF 1-10 deg/s) |
| `\statSuppRSOFCorrRSDepthBinTwoR` | `$r = 0.399$` | 0.3985511043608047 | notebook | Correlation between preferred depth and running speed (OF 10-100 deg/s) |
| `\statSuppRSOFCorrRSDepthBinTwoPval` | `$p < 0.0001$` | 0.0 | notebook | P-value of correlation (OF 10-100 deg/s) |
| `\statSuppRSOFCorrRSDepthBinThreeR` | `$r = 0.367$` | 0.3674632069984912 | notebook | Correlation between preferred depth and running speed (OF 100-1000 deg/s) |
| `\statSuppRSOFCorrRSDepthBinThreePval` | `$p < 0.0001$` | 0.0 | notebook | P-value of correlation (OF 100-1000 deg/s) |

Source notebook: `figsupp6_openloop.ipynb` (notebook, generated 2026-11-29T16:39:04)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppOpenloopRSCorrFiveDepthsMean` | `$r = -0.02$` | -0.02283104210494775 | notebook | Mean across sessions of the Pearson r between actual and virtual running speed, open-loop sessions with 5 virtual depths (Fig S6C) |
| `\statSuppOpenloopRSCorrFiveDepthsRange` | `$-0.26$ to $0.11$` | [-0.2573982991575298, 0.1085856205736677] | notebook | Range across sessions of the Pearson r between actual and virtual running speed, open-loop sessions with 5 virtual depths (Fig S6C) |
| `\statSuppOpenloopRSCorrFiveDepthsSessions` | `7` | 7 | notebook | Number of open-loop sessions with 5 virtual depths (Fig S6C) |
| `\statSuppOpenloopRSCorrFiveDepthsMice` | `2` | 2 | notebook | Number of mice with open-loop sessions with 5 virtual depths (Fig S6C) |
| `\statSuppOpenloopRSCorrEightDepthsMean` | `$r = 0.01$` | 0.01424208000413823 | notebook | Mean across sessions of the Pearson r between actual and virtual running speed, open-loop sessions with 8 virtual depths (Fig S6D) |
| `\statSuppOpenloopRSCorrEightDepthsRange` | `$-0.17$ to $0.17$` | [-0.1690714551848407, 0.1655716011947521] | notebook | Range across sessions of the Pearson r between actual and virtual running speed, open-loop sessions with 8 virtual depths (Fig S6D) |
| `\statSuppOpenloopRSCorrEightDepthsSessions` | `29` | 29 | notebook | Number of open-loop sessions with 8 virtual depths (Fig S6D) |
| `\statSuppOpenloopRSCorrEightDepthsMice` | `5` | 5 | notebook | Number of mice with open-loop sessions with 8 virtual depths (Fig S6D) |

Source notebook: `figsupp7_simulation_control.ipynb` (notebook, generated 2026-11-30T07:40:25)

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

Source notebook: `figsupp8_multidepth_receptive_fields.ipynb` (notebook, generated 2026-11-30T21:08:12)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppEightRFCorrNeurons` | `1,009` | 1009 | notebook | Depth-tuned neurons with significant multi-depth RFs in the RF correlation comparison (Fig S8D) |
| `\statSuppEightRFCorrSessions` | `5` | 5 | notebook | Number of multi-depth sessions in the RF correlation comparison (Fig S8D) |
| `\statSuppEightRFCorrMice` | `4` | 4 | notebook | Number of mice in the RF correlation comparison (Fig S8D) |
| `\statSuppEightRFCorrMedianContra` | `$r = 0.333$` | 0.3327426409473592 | notebook | Median Pearson r between single- and multi-depth contralateral RF volumes (Fig S8D) |
| `\statSuppEightRFCorrMedianIpsi` | `$r = 0.031$` | 0.030752978257216748 | notebook | Median Pearson r between single- and multi-depth ipsilateral RF volumes (Fig S8D) |
| `\statSuppEightRFCorrPval` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap p-value over mice and sessions, contralateral vs ipsilateral RF correlations (Fig S8D) |
| `\statSuppEightRFCorrMedianDiff` | `0.295` | 0.29536010582050765 | notebook | Median paired difference, contralateral minus ipsilateral RF correlation (Fig S8D) |
| `\statSuppEightRFCorrDiffCI` | `$[0.267, 0.388]$` | [0.26675635875679693, 0.38817253627329307] | notebook | 95% CI of the median contralateral minus ipsilateral RF correlation difference, hierarchical bootstrap (mice, sessions, neurons) (Fig S8D) |
| `\statSuppEightNBoots` | `20,000` | 20000 | notebook | Hierarchical bootstrap resamples of the Fig S8D and S8F tests |
| `\statSuppEightSigRFSessionsSingle` | `84` | 84 | notebook | Number of single-depth sessions (Fig S8E) |
| `\statSuppEightSigRFMedianSingle` | `46.4\%` | 0.464367816091954 | notebook | Median proportion of depth-tuned neurons with significant RFs across single-depth sessions (Fig S8E) |
| `\statSuppEightSigRFSessionsMulti` | `5` | 5 | notebook | Number of multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFMedianMulti` | `44.9\%` | 0.4492307692307692 | notebook | Median proportion of depth-tuned neurons with significant RFs across multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFSessionsTotal` | `89` | 89 | notebook | Number of single- and multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFMedianTotal` | `46.2\%` | 0.46195652173913043 | notebook | Median proportion of depth-tuned neurons with significant RFs across single- and multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFMiceTotal` | `11` | 11 | notebook | Number of mice, single- and multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFNeuronsTotal` | `28,894` | 28894 | notebook | Depth-tuned neurons, single- and multi-depth sessions (Fig S8E) |
| `\statSuppEightSigRFSigNeuronsTotal` | `17,961` | 17961 | notebook | Depth-tuned neurons with significant RFs, single- and multi-depth sessions (Fig S8E) |
| `\statSuppEightPeakDepthNeurons` | `1,009` | 1009 | notebook | Depth-tuned neurons with significant multi-depth RFs in the peak depth comparison (Fig S8F) |
| `\statSuppEightPeakDepthR` | `$r = 0.560$` | 0.559911167244551 | notebook | Spearman correlation of multi- vs single-depth RF peak depth (Fig S8F) |
| `\statSuppEightPeakDepthPval` | `$p < 0.0001$` | 0.0 | notebook | Hierarchical bootstrap p-value over mice and sessions of multi- vs single-depth RF peak depth (Fig S8F) |
| `\statSuppEightPeakDepthCI` | `$[0.436, 0.679]$` | [0.4358415447641547, 0.6794082101334002] | notebook | 95% CI of the multi- vs single-depth RF peak depth correlation, hierarchical bootstrap (mice, sessions, neurons) (Fig S8F) |
| `\statSuppEightPeakDepthMedianRatio` | `0.941` | 0.9411959108784114 | notebook | Median ratio of multi- to single-depth RF peak depth (Fig S8F) |
| `\statSuppEightPeakDepthRatioIQR` | `0.669--1.493` | [0.6686273612328049, 1.492754275820533] | notebook | Interquartile range of the multi- to single-depth RF peak depth ratio (Fig S8F) |

Source notebook: `figsupp9_v1_depth_map.ipynb` (notebook, generated 2026-11-30T21:04:43)

| Macro Name | Formatted Value | Raw Value | Source | Description / Manuscript Context |
| :--- | :---: | :---: | :---: | :--- |
| `\statSuppNineRFNeuronsTotal` | `16,952` | 16952 | notebook | Total depth-selective neurons with significant receptive fields |
| `\statSuppNineRFSessionsTotal` | `84` | 84 | notebook | Total sessions contributing to RF mapping |
| `\statSuppNineRFMiceTotal` | `7` | 7 | notebook | Total mice contributing to RF mapping |
| `\statSuppNineNearUncorrected` | `4,177` | 4177 | notebook | Neurons preferring near depths (<20 cm) uncorrected |
| `\statSuppNineMidUncorrected` | `8,016` | 8016 | notebook | Neurons preferring intermediate depths (20-100 cm) uncorrected |
| `\statSuppNineFarUncorrected` | `4,759` | 4759 | notebook | Neurons preferring far depths (>100 cm) uncorrected |
| `\statSuppNineNearCorrected` | `3,356` | 3356 | notebook | Neurons preferring near depths (<20 cm) corrected for viewing angle |
| `\statSuppNineMidCorrected` | `7,203` | 7203 | notebook | Neurons preferring intermediate depths (20-100 cm) corrected for viewing angle |
| `\statSuppNineFarCorrected` | `6,393` | 6393 | notebook | Neurons preferring far depths (>100 cm) corrected for viewing angle |
| `\statSuppNineGradientPvalCorrected` | `$p = 2.81e-09$` | 2.814452587048605e-09 | notebook | Significance of 3D RF depth gradient across visual space (corrected) |
| `\statSuppNineGradientPvalUncorrected` | `$p = 0.0382$` | 0.03820871001238729 | notebook | Significance of depth gradient across visual space (uncorrected) |
| `\statSuppNineGradientDTwoCorrected` | `$\chi^2 = 39.38$` | 39.376996114250574 | notebook | Mahalanobis d2 (chi2, 2 df) of the mean bootstrap depth gradient (k_azi, k_ele) vs (0, 0), corrected depth (Fig S9E) |
| `\statSuppNineGradientDTwoUncorrected` | `$\chi^2 = 6.53$` | 6.529383557129279 | notebook | Mahalanobis d2 (chi2, 2 df) of the mean bootstrap depth gradient (k_azi, k_ele) vs (0, 0), uncorrected depth (Fig S9G) |
| `\statSuppNineGradientSlopesCorrected` | `$(-0.0119, -0.0084)$` | [-0.011918909129167618, -0.00841491053025992] | notebook | Mean bootstrap slope of log preferred depth vs RF azimuth and elevation (k_azi, k_ele; log(m) per degree), corrected depth (Fig S9E) |
| `\statSuppNineGradientSlopesCICorrected` | `$[-0.0166, -0.0085]$, $[-0.0157, 0.0019]$` | [[-0.01664712784357556, -0.00845011500819367], [-0.01567490141126084, 0.0018977617882982147]] | notebook | 95% CI of k_azi and k_ele, hierarchical bootstrap (mice, sessions, neurons), corrected depth (Fig S9E) |
| `\statSuppNineGradientSlopesUncorrected` | `$(-0.0033, -0.0065)$` | [-0.0033034564925693475, -0.006495154086316182] | notebook | Mean bootstrap slope of log preferred depth vs RF azimuth and elevation (k_azi, k_ele; log(m) per degree), uncorrected depth (Fig S9G) |
| `\statSuppNineGradientSlopesCIUncorrected` | `$[-0.0076, -0.0001]$, $[-0.0136, 0.0046]$` | [[-0.00764276465705142, -0.00013752364959394427], [-0.013614551646593155, 0.004599847946374649]] | notebook | 95% CI of k_azi and k_ele, hierarchical bootstrap (mice, sessions, neurons), uncorrected depth (Fig S9G) |
| `\statSuppNineGradientNBoots` | `20,000` | 20000 | notebook | Hierarchical bootstrap resamples (mice, sessions, neurons) of the depth gradient (Fig S9E, G) |
| `\statSuppNineAPCorrR` | `$r = -0.140$` | -0.1395482593386878 | notebook | Correlation between preferred depth and anterior-posterior location in V1 |
| `\statSuppNineAPCorrCI` | `$[-0.227, -0.073]$` | [-0.22703918918282515, -0.07286105110869] | notebook | 95% CI of the AP correlation, hierarchical bootstrap (mice, sessions, neurons) |
| `\statSuppNineAPCorrPval` | `$p = 0.0006$` | 0.0006 | notebook | p-value of correlation between preferred depth and anterior-posterior location in V1, two-sided hierarchical bootstrap (mice, sessions, neurons) |

Source notebook: `methods_dataset_tables.ipynb` (notebook, generated 2026-11-29T20:05:29)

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
| `\statTableSOneOpenLoopNeurons` | `23,921` | 23921 | notebook | Total recorded neurons in open loop experiments (Table S1) |
| `\statTableSOneOpenLoopMice` | `7` | 7 | notebook | Mice in open loop experiments (Table S1) |
| `\statTableSOneOpenLoopSessions` | `36` | 36 | notebook | Imaging sessions in open loop experiments (Table S1) |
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
