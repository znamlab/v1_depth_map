"""Generate Extended Data Table 2 (Summary of statistical tests) from notebook YAMLs.

Reads only the notebook-emitted YAML files under `v1_depth_map/stats/generated/`
(no data drive required) and renders a LaTeX table in the style of Extended Data
Table 1 in `body.tex`.

Like `build_manuscript_stats.py`, this is a pure formatter: every number in the table,
including test statistics, bootstrap resample counts and mouse counts, is read from a
YAML key the producing notebook exported. A required key that is missing raises; an
optional key (CIs, test statistics) renders as "--" and is listed by `write_stats_table`
so the gap is visible until the notebook is re-run.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

STATS_DIR = Path(__file__).parent
GENERATED_DIR = STATS_DIR / "generated"
DEFAULT_OUTPUT_TEX = STATS_DIR / "extended_data_table_stats.tex"

MISSING = "--"


def load_yamls(gen_dir: Path = GENERATED_DIR) -> dict[str, dict[str, Any]]:
    """Load all `stats_*.yaml` files keyed by notebook stem."""
    data: dict[str, dict[str, Any]] = {}
    for path in sorted(gen_dir.glob("stats_*.yaml")):
        stem = path.stem.replace("stats_", "")
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        data[stem] = doc.get("metrics", doc)
    return data


class StatsTable:
    """Row builder: `req` for keys the table cannot do without, `opt` for the rest."""

    def __init__(self, stats: dict[str, dict[str, Any]]):
        self.stats = stats
        self.rows: list[dict[str, str]] = []
        self.missing_optional: list[str] = []
        self.n_boots: set[int] = set()

    def req(self, nb: str, key: str) -> Any:
        if nb not in self.stats:
            raise KeyError(f"stats_{nb}.yaml not found in generated/")
        if key not in self.stats[nb]:
            raise KeyError(f"{nb}: required key '{key}' not exported by the notebook")
        return self.stats[nb][key]["raw"]

    def opt(self, nb: str, key: str, label: str) -> Any:
        val = self.stats.get(nb, {}).get(key, {}).get("raw")
        if val is None:
            self.missing_optional.append(f"{nb}:{key} ({label})")
        return val

    def boots(self, nb: str, key: str, label: str) -> Any:
        """Optional bootstrap resample count, collected for the caption."""
        val = self.opt(nb, key, label)
        if val is not None:
            self.n_boots.add(int(val))
        return val

    def add(
        self,
        panel: str,
        comparison: str,
        sample_size: str,
        test: str,
        estimate: str,
        stat_df: str,
        pval: str,
    ) -> None:
        self.rows.append(
            {
                "Panel": panel,
                "Comparison": comparison,
                "Sample size": sample_size,
                "Test (sidedness; levels)": test,
                r"Estimate / effect size (95\% CI)": estimate,
                "Stat / df": stat_df,
                "Exact $P$": pval,
            }
        )


# ----------------------------------------------------------------- formatting


def _fmt_int(value: Any) -> str:
    return MISSING if value is None else f"{int(round(float(value))):,}"


def _fmt_k(n: Any) -> str:
    """`20k` for 20,000; the exact count when it is not a multiple of 1,000."""
    if n is None:
        return MISSING
    n = int(n)
    return f"{n // 1000}k" if n % 1000 == 0 else f"{n:,}"


def _hb(levels: str, sidedness: str = "2-sided") -> str:
    """Test-column label; the resample count `B` is shared and stated in the caption."""
    return f"HB ({sidedness}; {levels})"


def _caption_n_boots(n_boots: set[int]) -> str:
    """The single resample count for the caption; raises if the notebooks disagree."""
    if len(n_boots) > 1:
        raise ValueError(
            f"Hierarchical bootstraps use different resample counts {sorted(n_boots)}: "
            "the caption states a single B, so give B per row again"
        )
    return f"{next(iter(n_boots)):,}".replace(",", "{,}") if n_boots else MISSING


def _p_floor(n_boots: Any) -> float | None:
    """Finest two-sided p a bootstrap of `n_boots` draws can resolve (2 / B)."""
    return None if n_boots is None else 2.0 / int(n_boots)


def _fmt_p_inner(p: Any, floor: float | None = None) -> str:
    """Format a P value (without outer `$`) with `=` or `<` prefix."""
    if p is None:
        raise ValueError("p-value is None: the producing notebook did not export it")
    p = float(p)
    if p == 0.0 or (floor is not None and p < floor):
        return f"< {floor:g}" if floor is not None else "< 0.0001"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10**exp)
        return f"= {mant:.2f} \\times 10^{{{exp}}}"
    if p < 0.01:
        return f"= {p:.4f}"
    if p >= 0.9995:
        return "= 1.0"
    return f"= {p:.3f}"


def _fmt_p(p: Any, floor: float | None = None) -> str:
    """`$0.032$` for an exact value, `$< 0.0001$` at the bootstrap resolution floor."""
    inner = _fmt_p_inner(p, floor)
    return f"${inner[2:]}$" if inner.startswith("= ") else f"${inner}$"


def _fmt_ci(ci: Any, decimals: int = 3) -> str:
    """` ($[lo, hi]$)`, or an empty string when the CI was not exported."""
    if ci is None:
        return ""
    lo, hi = (float(v) for v in ci)
    lo = 0.0 if abs(lo) < 0.5 * 10 ** (-decimals) else lo
    hi = 0.0 if abs(hi) < 0.5 * 10 ** (-decimals) else hi
    return f" ($[{lo:.{decimals}f}, {hi:.{decimals}f}]$)"


def _fmt_fixed(value: Any, decimals: int = 2) -> str:
    """Unsigned fixed-point; a value that rounds to zero is written `0.00`, not `-0.00`."""
    value = float(value)
    if abs(value) < 0.5 * 10 ** (-decimals):
        return f"{0.0:.{decimals}f}"
    return f"{value:.{decimals}f}"


def _fmt_signed(value: Any, decimals: int = 3) -> str:
    """Explicit sign for a difference; a value that rounds to zero is written unsigned."""
    value = float(value)
    if abs(value) < 0.5 * 10 ** (-decimals):
        return f"{0.0:.{decimals}f}"
    return f"{value:+.{decimals}f}"


# ----------------------------------------------------------------- table rows


def build_stats_dataframe(
    gen_dir: Path = GENERATED_DIR,
) -> tuple[pd.DataFrame, list[str]]:
    """Build the statistical summary table and the list of optional keys not yet exported."""
    t = StatsTable(load_yamls(gen_dir))
    req, opt, add = t.req, t.opt, t.add

    # --- Fig. 1p: Multi-day preferred depth stability ---
    nb = "figure1_depth_selectivity"
    b_1p = t.boots(nb, "multiday_n_boots", "Fig. 1p resamples")
    add(
        r"Fig.\ 1p",
        r"Preferred depth, day $N$ vs.\ $N+1$",
        (
            f"{_fmt_int(req(nb, 'multiday_n_pairs'))} pairs "
            f"({_fmt_int(req(nb, 'multiday_n_tracked_neurons'))} neurons, "
            f"{_fmt_int(req(nb, 'multiday_n_sessions'))} sess., "
            f"{_fmt_int(req(nb, 'multiday_n_mice'))} mice)"
        ),
        f"Spearman $r$; {_hb('M/S/P')}",
        f"$r = {req(nb, 'multiday_pref_depth_r'):.3f}$"
        + _fmt_ci(opt(nb, "multiday_pref_depth_ci", "Fig. 1p 95% CI")),
        MISSING,
        _fmt_p(req(nb, "multiday_pref_depth_pval"), _p_floor(b_1p)),
    )

    # --- Fig. 2e: 5-model comparison (all 10 pairwise comparisons) ---
    nb = "figure2_rsof_integration"
    b_2e = t.boots(nb, "model_comparison_n_boots", "Fig. 2e resamples")
    fig2e_n = (
        f"{_fmt_int(req(nb, 'model_comparison_n_sessions'))} sess. "
        f"({_fmt_int(req(nb, 'model_comparison_n_neurons'))} neurons, "
        f"{_fmt_int(opt(nb, 'model_comparison_n_mice', 'Fig. 2e mice'))} mice)"
    )
    fig2e_pairs = [
        ("grs_vs_gadd", r"Best-fit prop.: RS vs.\ Additive"),
        ("grs_vs_g2d", r"Best-fit prop.: RS vs.\ Conjunctive"),
        ("gof_vs_gadd", r"Best-fit prop.: OF vs.\ Additive"),
        ("gof_vs_g2d", r"Best-fit prop.: OF vs.\ Conjunctive"),
        ("gratio_vs_gadd", r"Best-fit prop.: Ratio vs.\ Additive"),
        ("gratio_vs_g2d", r"Best-fit prop.: Ratio vs.\ Conjunctive"),
        ("grs_vs_gof", r"Best-fit prop.: RS vs.\ OF"),
        ("grs_vs_gratio", r"Best-fit prop.: RS vs.\ Ratio"),
        ("gof_vs_gratio", r"Best-fit prop.: OF vs.\ Ratio"),
        ("gadd_vs_g2d", r"Best-fit prop.: Additive vs.\ Conjunctive"),
    ]
    for key_sfx, label in fig2e_pairs:
        d_val = opt(
            nb, f"model_comparison_diff_{key_sfx}", f"Fig. 2e median diff ({key_sfx})"
        )
        ci_val = opt(
            nb, f"model_comparison_ci_{key_sfx}", f"Fig. 2e 95% CI ({key_sfx})"
        )
        est = (
            f"$\\Delta\\mathrm{{med}} = {_fmt_signed(d_val)}$" + _fmt_ci(ci_val)
            if d_val is not None
            else MISSING
        )
        add(
            r"Fig.\ 2e",
            label,
            fig2e_n,
            f"Median diff.; {_hb('M/S')}",
            est,
            MISSING,
            _fmt_p(req(nb, f"model_comparison_pval_{key_sfx}"), _p_floor(b_2e)),
        )

    # --- Fig. 2h-k: Closed-loop vs. open-loop ---
    nb = "figure2_openloop"
    b_ol = t.boots(nb, "openloop_n_boots", "Fig. 2h-k resamples")
    ol_n = (
        f"{_fmt_int(req(nb, 'openloop_n_neurons'))} neurons "
        f"({_fmt_int(req(nb, 'openloop_n_sessions'))} sess., "
        f"{_fmt_int(req(nb, 'openloop_n_mice'))} mice)"
    )
    add(
        r"Fig.\ 2h",
        "Peak response ratio, CL / OL",
        ol_n,
        rf"Median ratio vs.\ 1; {_hb('M/S/N')}",
        f"$\\mathrm{{med}} = {req(nb, 'amplitude_ratio_median'):.2f}$"
        + _fmt_ci(opt(nb, "amplitude_ratio_ci", "Fig. 2h 95% CI"), 2),
        MISSING,
        _fmt_p(req(nb, "amplitude_ratio_pval"), _p_floor(b_ol)),
    )
    add(
        r"Fig.\ 2i",
        r"Preferred running speed, CL vs.\ OL",
        ol_n,
        f"Spearman $r$; {_hb('M/S/N')}",
        f"$r = {req(nb, 'rs_correlation_r'):.3f}$"
        + _fmt_ci(opt(nb, "rs_correlation_ci", "Fig. 2i 95% CI")),
        MISSING,
        _fmt_p(req(nb, "rs_correlation_pval"), _p_floor(b_ol)),
    )
    add(
        r"Fig.\ 2j",
        r"Preferred optic flow speed, CL vs.\ OL",
        ol_n,
        f"Spearman $r$; {_hb('M/S/N')}",
        f"$r = {req(nb, 'of_correlation_r'):.3f}$"
        + _fmt_ci(opt(nb, "of_correlation_ci", "Fig. 2j 95% CI")),
        MISSING,
        _fmt_p(req(nb, "of_correlation_pval"), _p_floor(b_ol)),
    )
    add(
        r"Fig.\ 2k",
        r"Decoding error diff. (OL $-$ CL, octaves)",
        (
            f"{_fmt_int(req(nb, 'decoder_n_sessions_total'))} sess. "
            f"({_fmt_int(req(nb, 'decoder_n_mice'))} mice)"
        ),
        rf"Median diff. vs.\ 0; {_hb('M/S')}",
        f"$\\Delta\\mathrm{{med}} = {req(nb, 'decoder_error_diff_median'):.2f}$"
        + _fmt_ci(req(nb, "decoder_error_diff_ci"), 2),
        MISSING,
        _fmt_p(req(nb, "decoder_error_diff_pval"), _p_floor(b_ol)),
    )

    # --- Fig. 3f: Motorized wheel ---
    nb = "figure3_depth_cells"
    b_3f = t.boots(nb, "motorized_n_boots", "Fig. 3f resamples")
    add(
        r"Fig.\ 3f",
        r"Free pref. depth vs.\ motorized RS/OF ratio",
        (
            f"{_fmt_int(req(nb, 'motorized_depth_tuned_neurons'))} neurons "
            f"({_fmt_int(opt(nb, 'motorized_n_sessions', 'Fig. 3f sessions'))} sess., "
            f"{_fmt_int(opt(nb, 'motorized_n_mice', 'Fig. 3f mice'))} mice)"
        ),
        f"Spearman $r$; {_hb('M/S/N')}",
        f"$r = {req(nb, 'motorized_depth_r'):.3f}$"
        + _fmt_ci(opt(nb, "motorized_depth_ci", "Fig. 3f 95% CI")),
        MISSING,
        _fmt_p(req(nb, "motorized_depth_pval"), _p_floor(b_3f)),
    )

    # --- Fig. 4e: 3D RF peak depth vs. trial-averaged preferred depth ---
    nb = "figure4_receptive_fields"
    b_4e = t.boots(nb, "pop_n_boots", "Fig. 4e resamples")
    add(
        r"Fig.\ 4e",
        r"3D RF peak depth vs.\ trial-avg. pref. depth",
        (
            f"{_fmt_int(req(nb, 'pop_n_neurons'))} neurons "
            f"({_fmt_int(req(nb, 'pop_n_sessions'))} sess., "
            f"{_fmt_int(req(nb, 'pop_n_mice'))} mice)"
        ),
        f"Spearman $r$; {_hb('M/S/N')}",
        f"$r = {req(nb, 'pop_spearman_r'):.3f}$"
        + _fmt_ci(opt(nb, "pop_spearman_ci", "Fig. 4e 95% CI")),
        MISSING,
        _fmt_p(req(nb, "pop_spearman_p"), _p_floor(b_4e)),
    )

    # --- Extended Data Fig. 4c: Stimulus size control ---
    nb = "figsupp4_size_control"
    b_s4 = t.boots(nb, "size_control_n_boots", "ED Fig. 4c resamples")
    sz_n = (
        f"{_fmt_int(req(nb, 'size_control_n_neurons'))} neurons "
        f"({_fmt_int(req(nb, 'size_control_n_sessions'))} sess., "
        f"{_fmt_int(req(nb, 'size_control_n_mice'))} mice)"
    )
    for sfx, lbl in [
        ("five_ten", r"5$^\circ$ vs.\ 10$^\circ$"),
        ("five_twenty", r"5$^\circ$ vs.\ 20$^\circ$"),
        ("ten_twenty", r"10$^\circ$ vs.\ 20$^\circ$"),
    ]:
        add(
            r"ED Fig.\ 4c",
            f"Pref. depth ratio, {lbl} spheres",
            sz_n,
            rf"Median ratio vs.\ 1; {_hb('S/N')}",
            f"$\\mathrm{{med}} = {req(nb, f'size_control_ratio_{sfx}'):.2f}$"
            + _fmt_ci(
                opt(nb, f"size_control_ratio_ci_{sfx}", f"ED Fig. 4c ratio CI ({sfx})"),
                2,
            ),
            MISSING,
            _fmt_p(req(nb, f"size_control_ratio_pval_{sfx}"), _p_floor(b_s4)),
        )
        add(
            r"ED Fig.\ 4c",
            f"Pref. depth corr., {lbl} spheres",
            sz_n,
            f"Spearman $r$; {_hb('S/N')}",
            f"$r = {req(nb, f'size_control_corr_r_{sfx}'):.3f}$"
            + _fmt_ci(
                opt(nb, f"size_control_corr_ci_{sfx}", f"ED Fig. 4c corr CI ({sfx})")
            ),
            MISSING,
            _fmt_p(req(nb, f"size_control_corr_pval_{sfx}"), _p_floor(b_s4)),
        )

    # --- Extended Data Fig. 8d, f: Multi-depth vs. single-depth RFs ---
    nb = "figsupp8_multidepth_receptive_fields"
    b_s8 = t.boots(nb, "rf_n_boots", "ED Fig. 8d,f resamples")
    md_n = (
        f"{_fmt_int(req(nb, 'rf_corr_n_neurons'))} neurons "
        f"({_fmt_int(req(nb, 'rf_corr_n_sessions'))} sess., "
        f"{_fmt_int(req(nb, 'rf_corr_n_mice'))} mice)"
    )
    diff_8d = opt(nb, "rf_corr_median_diff", "ED Fig. 8d median paired diff.")
    est_8d = (
        f"med $r = {req(nb, 'rf_corr_median_contra'):.3f}$ "
        f"vs.\\ ${req(nb, 'rf_corr_median_ipsi'):.3f}$"
    )
    if diff_8d is not None:
        est_8d += f"; $\\Delta\\mathrm{{med}} = {_fmt_signed(diff_8d)}$" + _fmt_ci(
            opt(nb, "rf_corr_diff_ci", "ED Fig. 8d 95% CI")
        )
    add(
        r"ED Fig.\ 8d",
        r"3D RF vol. Pearson $r$, contra vs.\ ipsi",
        md_n,
        f"Paired median diff.; {_hb('M/S/N')}",
        est_8d,
        MISSING,
        _fmt_p(req(nb, "rf_corr_mannwhitney_p"), _p_floor(b_s8)),
    )
    iqr_8f = req(nb, "peak_depth_ratio_iqr")
    add(
        r"ED Fig.\ 8f",
        r"RF peak depth, multi- vs.\ single-depth",
        md_n,
        f"Spearman $r$; {_hb('M/S/N')}",
        (
            f"$r = {req(nb, 'peak_depth_spearman_r'):.3f}$"
            + _fmt_ci(opt(nb, "peak_depth_spearman_ci", "ED Fig. 8f 95% CI"))
            + f" (ratio {req(nb, 'peak_depth_median_ratio'):.2f}, "
            f"IQR {iqr_8f[0]:.2f}--{iqr_8f[1]:.2f})"
        ),
        MISSING,
        _fmt_p(req(nb, "peak_depth_spearman_p"), _p_floor(b_s8)),
    )

    # --- Extended Data Fig. 9e, g: Visual-field depth gradient ---
    nb = "figsupp9_v1_depth_map"
    t.boots(nb, "gradient_n_boots", "ED Fig. 9e,g resamples")
    rf_n = (
        f"{_fmt_int(req(nb, 'rf_n_neurons_total'))} neurons "
        f"({_fmt_int(req(nb, 'rf_n_sessions_total'))} sess., "
        f"{_fmt_int(opt(nb, 'rf_n_mice_total', 'ED Fig. 9 mice'))} mice)"
    )
    for panel, sfx, lbl in [
        (r"ED Fig.\ 9e", "corrected", "corrected"),
        (r"ED Fig.\ 9g", "uncorrected", "uncorrected"),
    ]:
        slopes = opt(nb, f"gradient_slopes_{sfx}", f"{panel} slopes (k_azi, k_ele)")
        slopes_ci = opt(nb, f"gradient_slopes_ci_{sfx}", f"{panel} slope CIs")
        d2 = opt(nb, f"gradient_d2_{sfx}", f"{panel} chi2 statistic")
        if slopes is None:
            est = MISSING
        else:
            est = (
                rf"$(k_\mathrm{{azi}}, k_\mathrm{{ele}}) = "
                rf"({_fmt_signed(slopes[0], 4)}, {_fmt_signed(slopes[1], 4)})$"
            )
            if slopes_ci is not None:
                est += _fmt_ci(slopes_ci[0], 4) + _fmt_ci(slopes_ci[1], 4)
        add(
            panel,
            f"Visual-field depth gradient ({lbl})",
            rf_n,
            f"Multivariate $Z$-test; {_hb('M/S/N', 'omnibus')}",
            est,
            f"$\\chi^2 = {d2:.2f}$, df $= 2$" if d2 is not None else "df $= 2$",
            _fmt_p(req(nb, f"gradient_pval_{sfx}")),
        )

    # --- Extended Data Fig. 10d-p: Drifting gratings ---
    nb = "figsupp10_gratings"
    b_s10 = t.boots(nb, "corr_n_boots", "ED Fig. 10 resamples")
    n_perm = opt(nb, "dsi_n_perm", "ED Fig. 10e permutations")
    g_sess = (
        f"{_fmt_int(req(nb, 'n_sessions'))} sess., {_fmt_int(req(nb, 'n_mice'))} mice"
    )
    chi2_10d = opt(nb, "overlap_chi2", "ED Fig. 10d Mantel-Haenszel chi2")
    add(
        r"ED Fig.\ 10d",
        r"Depth-sel. $\times$ SF/TF-tuned overlap",
        f"{_fmt_int(req(nb, 'n_neurons'))} neurons ({g_sess})",
        "Mantel--Haenszel (2-sided; stratified by S)",
        (
            f"OR $= {req(nb, 'overlap_or'):.2f}$ "
            f"({_fmt_int(req(nb, 'n_both'))} vs.\\ "
            f"{req(nb, 'n_both_expected'):.1f} exp.)"
        ),
        f"$\\chi^2 = {chi2_10d:.2f}$, df $= 1$" if chi2_10d is not None else "df $= 1$",
        _fmt_p(req(nb, "overlap_p")),
    )
    add(
        r"ED Fig.\ 10e",
        r"DSI, depth-sel. vs.\ other SF/TF",
        (
            f"{_fmt_int(req(nb, 'n_both'))} vs.\\ "
            f"{_fmt_int(req(nb, 'n_sftf_other'))} neurons ({g_sess})"
        ),
        f"Stratified permutation (2-sided; {_fmt_k(n_perm)} perm.)",
        (
            f"med ${req(nb, 'dsi_median_depth'):.2f}$ vs.\\ "
            f"${req(nb, 'dsi_median_other'):.2f}$; "
            f"$\\Delta\\mathrm{{med}}_w = {_fmt_signed(req(nb, 'dsi_diff'))}$"
        ),
        MISSING,
        _fmt_p(req(nb, "dsi_p")),
    )
    chi2_10f = opt(nb, "dir_chi2", "ED Fig. 10f chi2 statistic")
    v_10f = opt(nb, "dir_cramers_v", "ED Fig. 10f Cramér's V")
    df_10f = opt(nb, "dir_df", "ED Fig. 10f degrees of freedom")
    df_10f_str = f"df $= {_fmt_int(df_10f)}$"
    add(
        r"ED Fig.\ 10f",
        "Preferred drift direction (8 bins)",
        (
            f"{_fmt_int(req(nb, 'dir_tuned_n_depth'))} vs.\\ "
            f"{_fmt_int(req(nb, 'dir_tuned_n_other'))} neurons ({g_sess})"
        ),
        r"Pearson $\chi^2$ test (omnibus; 8 bins)",
        f"Cram\\'er's $V = {v_10f:.2f}$" if v_10f is not None else MISSING,
        f"$\\chi^2 = {chi2_10f:.2f}$, {df_10f_str}"
        if chi2_10f is not None
        else df_10f_str,
        _fmt_p(req(nb, "dir_p")),
    )
    for panel, key_pfx, lbl in [
        (r"ED Fig.\ 10g", "speedDepth", r"Pref. grating speed vs.\ pref. depth"),
        (r"ED Fig.\ 10h", "tfDepth", r"Pref. TF vs.\ pref. depth"),
        (r"ED Fig.\ 10i", "sfDepth", r"Pref. SF vs.\ pref. depth"),
        (r"ED Fig.\ 10j", "sfOf", r"Pref. SF vs.\ pref. optic flow"),
        (r"ED Fig.\ 10g--j*", "sfRs", r"Pref. SF vs.\ pref. running speed"),
    ]:
        add(
            panel,
            lbl,
            f"{_fmt_int(req(nb, f'{key_pfx}_n'))} neurons ({g_sess})",
            f"Spearman $r$; {_hb('S/N')} + Holm",
            f"$r = {req(nb, f'{key_pfx}_rho'):.2f}$"
            + _fmt_ci(opt(nb, f"{key_pfx}_ci", f"ED Fig. 10 {key_pfx} 95% CI"), 2),
            f"raw $p {_fmt_p_inner(req(nb, f'{key_pfx}_p'), _p_floor(b_s10))}$",
            f"$p_\\mathrm{{Holm}} {_fmt_p_inner(req(nb, f'{key_pfx}_p_holm'))}$",
        )

    df = pd.DataFrame(t.rows)
    df.attrs["n_boots"] = t.n_boots
    return df, t.missing_optional


def render_latex_table(df: pd.DataFrame) -> str:
    """Render `df` as a Nature-style Extended Data LaTeX table."""
    n_boots = _caption_n_boots(df.attrs.get("n_boots", set()))
    lines = [
        "% Auto-generated by v1_depth_map/stats/extended_data_stats_table.ipynb",
        "% Paste into body.tex after Extended Data Table 1 (tab:methods_compact_summary).",
        "% Needs \\usepackage{pdflscape} (landscape) and \\usepackage{graphicx} (resizebox).",
        r"\begin{landscape}",
        r"\begin{fulltable}",
        r"\centering",
        r"\linespread{1.0}\normalfont\sffamily\fontsize{6.5}{8}\selectfont",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\tabcolsep}{3pt}",
        (
            r"\caption{Summary of statistical analyses. HB, hierarchical bootstrap with "
            rf"$B = {n_boots}$ resamples; M/S/N, resampling over mice, sessions, and neurons; M/S, mice and "
            r"sessions; M/S/P, mice, sessions, and consecutive-day pairs; S/N, sessions and "
            r"neurons (2 mice, not resampled); CL, closed loop; OL, open loop; RS, running "
            r"speed; OF, optic flow; OR, odds ratio. "
            r"Bootstrap $P$ values below the resolution of the resampling "
            r"($2/B$) are reported as that limit. *Fifth pair included in the 5-pair "
            r"Holm--Bonferroni correction (not plotted).}"
        ),
        r"\label{tab:stats_summary}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lllllll}",
        r"\hline",
        " & ".join(f"\\textbf{{{c}}}" for c in df.columns) + r" \\",
        r"\hline",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(row[c]) for c in df.columns) + r" \\")
    lines.extend(
        [r"\hline", r"\end{tabular}}", r"\end{fulltable}", r"\end{landscape}", ""]
    )
    return "\n".join(lines)


def write_stats_table(
    gen_dir: Path = GENERATED_DIR,
    output_tex: Path = DEFAULT_OUTPUT_TEX,
) -> tuple[pd.DataFrame, str, list[str]]:
    df, missing = build_stats_dataframe(gen_dir)
    tex = render_latex_table(df)
    output_tex.write_text(tex, encoding="utf-8")
    return df, tex, missing


if __name__ == "__main__":
    df_out, tex_out, missing_out = write_stats_table()
    print(f"Wrote {DEFAULT_OUTPUT_TEX} ({len(df_out)} rows)")
    if missing_out:
        print(f"Optional YAML fields not yet exported ({len(missing_out)}):")
        for item in missing_out:
            print(f"  - {item}")
