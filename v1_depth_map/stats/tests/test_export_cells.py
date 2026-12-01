"""Execute every notebook's stats export cell against stub data.

No 2P caches, no external drive, no kernel: each export cell is sliced from its
"# Export statistics" marker and exec'd with stand-in variables. This is what catches
a broken export before a multi-hour notebook run does - in particular
`f"{r:.3f}"` on the ndarray `hierarchical_bootstrap_stats` returns, which raises
TypeError and leaves the previous (possibly hand-entered) YAML silently in place.
"""

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIGURES_DIR = Path(__file__).resolve().parents[2] / "figures"
MARKER = "# Export statistics for manuscript tracking"
UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")

SESSIONS = ["PZAH6.4b_S1", "PZAG3.4f_S2", "PZAH8.2h_S3", "PZAH8.2i_S4"]


def _neurons(n, extra=None):
    """A stand-in neurons_df with the columns the export cells touch."""
    df = pd.DataFrame(
        {
            "session": [SESSIONS[i % len(SESSIONS)] for i in range(n)],
            "is_depth_neuron": np.arange(n) % 3 == 0,
        }
    )
    df["mouse"] = df["session"].str.split("_").str[0]
    for col, value in (extra or {}).items():
        df[col] = value(n) if callable(value) else value
    return df


def _describe(values):
    return pd.Series(values).describe()


def _stubs(name):
    rng = np.random.default_rng(0)
    if name == "figure1_depth_selectivity":
        # 19 sessions across 4 mice, matching the multi-day cohort the export counts
        sessions_md = [f"MOUSE{m}_S{s}" for m in range(4) for s in range(5)][:19]
        neurons_df_multiday = pd.DataFrame({"session": sessions_md})
        neurons_df_multiday["mouse"] = (
            neurons_df_multiday["session"].str.split("_").str[0]
        )
        # one row per tracked neuron, one column per day; NaN where it was not tracked,
        # so the export's dropna() pairing is actually exercised
        day_values = rng.normal(size=(300, 5))
        day_values[rng.random((300, 5)) < 0.3] = np.nan
        return dict(
            results_all=_neurons(400),
            neurons_df_all=_neurons(59937),
            neurons_df_multiday=neurons_df_multiday,
            df_pivot_multiday=pd.DataFrame(day_values, columns=[1, 2, 3, 4, 5]),
            x_vals=list(range(345)),
            rho_md=np.float64(0.71),
            pval_md=np.float64(0.0),
            ci_md=np.array([0.65, 0.77]),
            N_BOOTS_MD=20000,
            mouse_list=pd.DataFrame({"sex": ["male"] + ["female"] * 6}),
        )
    if name == "figure2_openloop":
        return dict(
            neurons_df_sig_openloop=_neurons(3948),
            neurons_df_sig_openloop_depth_selective=_neurons(9429),
            # the export splits the decoder sessions by ndepths, so both counts have to
            # come back non-zero for the split to be exercised
            decoder_results=_neurons(
                34, {"ndepths": lambda n: np.where(np.arange(n) < 7, 5, 8)}
            ),
            ratios=pd.Series(rng.lognormal(0, 0.3, 3948)),
            pval_amp=np.float64(5.5e-07),
            ci_amp=np.array([0.95, 1.02]),
            r_rs=np.array([0.5512674]),
            pval_rs=np.float64(0.0),
            ci_rs=np.array([0.42, 0.55]),
            # the preferred-RS ratio test, whose r is an ndarray like all the others
            r=np.array([1.00004]),
            pval=np.float64(0.6238),
            r_of=np.array([0.7101559]),
            pval_of=np.float64(0.002),
            ci_of=np.array([0.47, 0.58]),
            n_boots=20000,
            # decoder error bootstrap: median open - closed (octaves), CI, p, counts
            r_err=np.array([0.35]),
            ci_err=np.array([0.2, 0.5]),
            pval_err=np.float64(0.0),
            n_err_closed_lower=30,
            n_dec_mice=12,
        )
    if name == "figure2_rsof_integration":
        models = ["grs", "gof", "gratio", "gadd", "g2d"]
        model_labels = {
            "grs": "Running speed",
            "gof": "Optic flow",
            "gratio": "RS/OF",
            "gadd": "Additive",
            "g2d": "Conjunctive",
        }
        # The bootstrap p-values the STATS cell hands over. The mix is deliberate:
        # an exactly-0.0 p (what calculate_pval_from_bootstrap really returns, and
        # what the 1/n_boots floor has to catch), one already at the floor, and two
        # non-significant ones, so both _fmt_pval branches run.
        explicit = {("gadd", "g2d"): 0.155, ("gof", "gratio"): 0.0423}
        model_comparison_pvals = {}
        for i, pair in enumerate(itertools.combinations(models, 2)):
            pval = explicit.get(pair, 0.0 if i % 2 else 5e-5)
            model_comparison_pvals[pair] = {
                "pval": pval,
                "pval_floored": max(pval, 1 / 20000),
                "median_diff": 0.3,
                "ci_low": 0.2,
                "ci_high": 0.4,
            }
        return dict(
            neurons_df_sig=_neurons(12000),
            # one row per session, as the bootstrap cell builds it (no mouse column)
            sessions_df=pd.DataFrame({"session": SESSIONS}),
            results_all=_neurons(
                25000,
                extra={
                    "iscell": 1,
                    "rsof_test_rsq_closedloop_g2d_sig": lambda n: np.arange(n) % 2 == 0,
                },
            ),
            models=models,
            model_labels=model_labels,
            model_comparison_pvals=model_comparison_pvals,
            n_boots=20000,
            thresholds={"g2d": 0.0016},
        )
    if name == "figure3_depth_cells":
        return dict(
            n_pop_k=271,
            r_f=np.float64(0.42),
            pval_f=np.float64(0.0021),
            ci_f=np.array([0.31, 0.52]),
            stat_df_f=_neurons(271),
            N_BOOTS_F=20000,
            n_pop=285,
            n_elong=266,
            n_sessions=4,
            n_mice=4,
            k_vm=3,
            components=r"$3^\circ$ (14\%), $43^\circ$ (76\%), $90^\circ$ (11\%)",
            rs_range_gi={"below": 38, "within": 210, "above": 37},
            ori_counts={"0": 67, "45": 103, "90": 39, "-45": 5},
            ELONGATION_CUTOFF=1.4,
        )
    if name == "figsupp9_v1_depth_map":
        df = _neurons(
            15697,
            extra={
                "preferred_depth_closedloop": lambda n: rng.uniform(0.02, 6, n),
                "preferred_depth_corrected": lambda n: rng.uniform(0.02, 6, n),
            },
        )
        return dict(
            neurons_df_sig=df,
            p_val_corrected=7.4e-09,
            p_val_uncorrected=0.0175,
            # ztest_2d statistic, mean bootstrap slopes (k_azi, k_ele) and their
            # percentile CIs (rows: 2.5 / 97.5, columns: azimuth / elevation)
            d2_corrected=37.5,
            d2_uncorrected=8.1,
            slopes_corrected=np.array([-0.0031, 0.0045]),
            slopes_uncorrected=np.array([-0.0012, 0.0021]),
            slopes_ci_corrected=np.array([[-0.0040, 0.0030], [-0.0022, 0.0060]]),
            slopes_ci_uncorrected=np.array([[-0.0025, 0.0005], [0.0001, 0.0040]]),
            coefs_corrected=rng.normal(size=(20000, 2)),
            # AP correlation: Spearman r, hierarchical bootstrap CI and p (floored at
            # 1 / n_boot), computed by the stats lines above the export marker
            r_ap_val=np.float64(-0.140),
            ap_ci=np.array([-0.227, -0.073]),
            p_ap_val=3e-4,
            p_ap_floor=1 / 20000,
            OUT_SFX="_spks",
        )
    if name == "figure4_receptive_fields":
        from v1_depth_map.figure_utils import rf_distance

        # k neurons in a session give k(k-1)/2 pairs, which count_neurons inverts
        n_neurons = {"PZAH6.4b_S1": 40, "PZAG3.4f_S2": 25, "PZAH8.2h_S3": 2}
        pairwise_df = pd.DataFrame(
            {
                "session": [
                    s for s, k in n_neurons.items() for _ in range(k * (k - 1) // 2)
                ],
            }
        )
        pairwise_df["roi_distance"] = rng.uniform(0, 900, len(pairwise_df))
        # panel E: two sessions from one mouse plus one from another
        depth_neurons = pd.DataFrame(
            {
                "session": ["PZAH17.1e_S1"] * 5
                + ["PZAH17.1e_S2"] * 3
                + ["PZAG16.3c_S1"] * 4
            }
        )
        return dict(
            depth_neurons=depth_neurons,
            rf_distance=rf_distance,
            pairwise_df=pairwise_df,
            rf_dist_counts=dict(n_sessions=3, n_mice=3, n_pairs=1080),
            # panel E: population correlation and its hierarchical bootstrap p-value
            r_pop_val=np.float64(0.518),
            p_pop=np.float64(0.0),
            p_pop_fmt="$p < 0.0001$",
            ci_pop=np.array([0.45, 0.58]),
            N_BOOTS_POP=20000,
            OUT_SFX="_spks",
        )
    if name == "figsupp8_multidepth_receptive_fields":
        # per-neuron tables whose per-session proportions are all_sig / all_sig_m,
        # so the export's consistency check is exercised
        n = 400
        neurons_df_single = _neurons(
            n,
            {
                "iscell": lambda n: (np.arange(n) % 4 != 0).astype(float),
                "rf_sig": lambda n: rng.random(n) < 0.5,
                "depth_tuning_test_spearmanr_rval_closedloop": lambda n: rng.uniform(
                    -1, 1, n
                ),
                "depth_tuning_test_spearmanr_pval_closedloop": lambda n: rng.uniform(
                    0, 0.2, n
                ),
            },
        )
        neurons_df = pd.DataFrame(
            {
                "session": ["PZAH17.1e_S1"] * 30 + ["PZAG16.3c_S1"] * 20,
                "is_depth_tuned": np.arange(50) % 2 == 0,
                "rf_sig": rng.random(50) < 0.5,
            }
        )
        from cottage_analysis.analysis import common_utils

        selected = neurons_df_single[
            (neurons_df_single["iscell"] == 1)
            & (
                common_utils.one_sided_pval_from_spearman(
                    neurons_df_single["depth_tuning_test_spearmanr_rval_closedloop"],
                    neurons_df_single["depth_tuning_test_spearmanr_pval_closedloop"],
                )
                < 0.05
            )
        ]
        multi = neurons_df[neurons_df["is_depth_tuned"]]
        corr_df = pd.DataFrame(
            {
                "session": ["PZAH17.1e_S1"] * 50 + ["PZAG16.3c_S1"] * 50,
                "rf_corr": rng.uniform(0.1, 0.6, 100),
                "rf_ipsi_corr": rng.uniform(-0.1, 0.2, 100),
            }
        )
        return dict(
            all_sig=list(selected.groupby("session", sort=False)["rf_sig"].mean()),
            all_sig_m=list(multi.groupby("session", sort=False)["rf_sig"].mean()),
            neurons_df_single=neurons_df_single,
            neurons_df=neurons_df,
            corr_df=corr_df,
            # panel F: RF peak depths (m) of the plotted neurons, returned by the panel
            peak_depth_df=pd.DataFrame(
                {
                    "session": ["PZAH17.1e_S1"] * 300 + ["PZAG16.3c_S1"] * 303,
                    "rf_preferred_depth_closedloop": rng.uniform(0.02, 20, 603),
                    "rf_preferred_depth_closedloop_multidepth": rng.uniform(
                        0.02, 20, 603
                    ),
                }
            ),
            stats=__import__("scipy").stats,
            OUT_SFX="_spks",
        )
    if name == "figsupp1_vis_stim_sync":
        return dict(
            desc_lag=_describe(rng.normal(26.6, 1.4, 60)),
            desc_frame_rate_2colour=_describe(rng.normal(124, 9, 25)),
            desc_frames_2colour=_describe(rng.normal(89.7, 5.1, 25)),
        )
    if name == "figsupp2_speed":
        return dict(all_data=_neurons(5000))
    if name == "figsupp3_depth_pop":
        df = _neurons(
            5000,
            {
                "depth_tuned": lambda n: np.arange(n) % 3 == 0,
                "preferred_depth_closedloop": lambda n: rng.uniform(0.02, 6, n),
            },
        )
        df["indicator"] = np.where(
            df["mouse"].str.startswith("PZAG"), "GCaMP6s", "GCaMP6f"
        )
        # both cohorts must be non-empty for the K/L split and the KS test
        df["ndepths"] = np.where(df["mouse"].isin(["PZAH6.4b", "PZAG3.4f"]), 5, 8)
        return dict(neurons_df_all=df)
    if name == "figsupp4_size_control":
        return dict(
            df=_neurons(314),
            select_neurons=pd.Series(np.ones(314, dtype=bool)),
            pairwise_stats=[
                {
                    "median_ratio": 1.05,
                    "pval_ratio": 0.588,
                    "r_corr": 0.769,
                    "pval_corr": 1.8e-62,
                    "ci_ratio": [0.98, 1.12],
                    "ci_corr": [0.70, 0.82],
                },
                {
                    "median_ratio": 1.00,
                    "pval_ratio": 0.812,
                    "r_corr": 0.754,
                    "pval_corr": 5.5e-59,
                    "ci_ratio": [0.93, 1.07],
                    "ci_corr": [0.69, 0.81],
                },
                {
                    "median_ratio": 1.00,
                    "pval_ratio": 0.951,
                    "r_corr": 0.766,
                    "pval_corr": 8.4e-62,
                    "ci_ratio": [0.94, 1.06],
                    "ci_corr": [0.70, 0.82],
                },
            ],
            n_boots=20000,
        )
    if name == "figsupp5_rsof":
        return dict(
            r_of_boot=np.array([-0.728]),
            pval_of_boot=0.0,
            r_rs_all_boot=np.array([0.013]),
            pval_rs_all_boot=0.715,
            bin_corrs=[0.617, 0.568, 0.489],
            bin_pvals=[0.0, 0.0, 0.0],
        )
    if name == "figsupp7_simulation_control":
        return dict(
            free={"n": 316, "n_ok": 297, "pct": 94.0},
            motor={"n": 295, "n_ok": 20, "pct": 7.0},
            n_sessions=4,
            n_mice=4,
        )
    raise KeyError(name)


# notebook stem -> the manuscript figure it must declare
OWNERS = {
    "figure1_depth_selectivity": "fig1",
    "figure2_openloop": "fig2",
    "figure2_rsof_integration": "fig2",
    "figure3_depth_cells": "fig3",
    "figure4_receptive_fields": "fig4",
    "figsupp1_vis_stim_sync": "supp",
    "figsupp2_speed": "supp",
    "figsupp3_depth_pop": "supp",
    "figsupp4_size_control": "supp",
    "figsupp5_rsof": "supp",
    "figsupp7_simulation_control": "supp",
    "figsupp8_multidepth_receptive_fields": "supp",
    "figsupp9_v1_depth_map": "supp",
}


def _export_cell_source(name):
    nb = json.loads((FIGURES_DIR / f"{name}.ipynb").read_text())
    cells = [
        c
        for c in nb["cells"]
        if c["cell_type"] == "code" and "export_figure_stats(" in "".join(c["source"])
    ]
    assert len(cells) == 1, f"{name}: expected 1 export cell, found {len(cells)}"
    source = "".join(cells[0]["source"])
    return source[source.index(MARKER) :]


def _run_export_cell(name):
    """Exec a notebook's export cell on stub data; return what it hands to the hook."""
    source = _export_cell_source(name)
    # swap the real hook for a capture so the test never writes to generated/
    source = re.sub(
        r"^from v1_depth_map\.stats import export_figure_stats$", "", source, flags=re.M
    )

    captured = {}
    namespace = _stubs(name)
    namespace.update(
        np=np,
        pd=pd,
        export_figure_stats=lambda nb_name, stats, figure=None: captured.update(
            name=nb_name, stats=stats, figure=figure
        ),
    )
    exec(compile(source, f"<{name} export cell>", "exec"), namespace)
    return captured


@pytest.mark.parametrize("name,figure", sorted(OWNERS.items()))
def test_export_cell_runs_and_emits_valid_macros(name, figure):
    captured = _run_export_cell(name)

    assert captured["name"] == name, "YAML must be keyed by the producing notebook"
    assert captured["figure"] == figure
    assert captured["stats"], "no metrics exported"

    for key, item in captured["stats"].items():
        formatted = str(item["formatted"])
        assert (
            len(UNESCAPED_DOLLAR.findall(formatted)) % 2 == 0
        ), f"{key}: {formatted!r} leaves math mode open"
        assert item["raw"] not in (None, ""), f"{key}: empty raw"
        assert re.match(r"^[A-Za-z]+$", item["latex_macro"]), f"{key}: bad macro name"
        assert item["description"], f"{key}: empty description"


def test_no_macro_is_defined_twice():
    """Every macro an export cell emits is unique, within and across notebooks.

    The cells are run rather than parsed: some macro names are built with f-strings,
    and their literal fragment is not a macro name. Two notebooks feed Fig. 2; they
    must not both claim the same macro.
    """
    owners = {}
    for name in OWNERS:
        for key, item in _run_export_cell(name)["stats"].items():
            macro = item["latex_macro"]
            assert (
                macro not in owners
            ), f"macro {macro} claimed by {owners[macro]} and {name}:{key}"
            owners[macro] = f"{name}:{key}"
    assert len(owners) >= 40


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
