"""Thesis-Visualisierungen: generiert alle Plots als PDF/PNG in thesis/figures/."""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats

from .core import welch_transform, normal_tail_prob, welch_tail_prob


# ---------------------------------------------------------------------------
# Globale Plot-Einstellungen
# ---------------------------------------------------------------------------

# Akademischer Stil: klar, druckfähig, schwarz-weiss-kompatibel
THESIS_RCPARAMS = {
    # Schriftgrössen sind bewusst grosszügig dimensioniert, damit Texte nach
    # der Quarto/LaTeX-Skalierung der eingebundenen PDFs (Figur ~12 inch breit,
    # Quarto-Textbereich ~6 inch -> Skalierung ~0.5) im Druck weiterhin gut
    # lesbar sind.
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.titlesize": 16,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.5,
}

# Farben: unterscheidbar auch in Graustufen, colorblind-freundlich
COLORS = {
    "empirisch": "#1f77b4",    # Blau
    "normal": "#ff7f0e",       # Orange
    "welch_orig": "#2ca02c",   # Grün
    "welch_recal": "#d62728",  # Rot
    "regression": "#333333",   # Dunkelgrau
    "welch_daumenregel": "#9467bd",  # Lila
}

# Linien-Stile: unterscheidbar auch ohne Farbe
LINESTYLES = {
    "empirisch": "-",
    "normal": "--",
    "welch_orig": "-.",
    "welch_recal": ":",
}


def _apply_thesis_style():
    """Wendet die Thesis-Plot-Einstellungen an."""
    plt.rcParams.update(THESIS_RCPARAMS)


def _save_figure(fig: plt.Figure, filename: str, figures_dir: Path):
    """Speichert Figure als PDF und PNG."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{filename}.pdf")
    fig.savefig(figures_dir / f"{filename}.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 1: Tail-Wahrscheinlichkeiten — Empirie vs. Modelle
# ---------------------------------------------------------------------------

def plot_tail_probability_comparison(
    tail_comparison: pd.DataFrame,
    instrument_name: str,
    figures_dir: Path,
    filename_prefix: str = "tail_prob",
) -> plt.Figure:
    """Tail-Wahrscheinlichkeiten: Empirie vs. Normal vs. Welch (log-Skala, vgl. Thesis §4.2).

    Panel A: Tail-Wahrscheinlichkeiten P(Z ≤ z) auf logarithmischer Skala.
    Panel B: Absoluter Prognosefehler |P_Modell − P_emp| — macht RMSE-Unterschiede
             sichtbar, die im Log-Plot des Panel A optisch verzerrt werden.
    """
    _apply_thesis_style()
    has_recal = "P_welch_recal" in tail_comparison.columns
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), height_ratios=[3, 2],
                                    sharex=True)
    fig.subplots_adjust(hspace=0.12)

    z = tail_comparison["Z"].values
    p_emp = tail_comparison["P_empirisch"].values

    # === Panel A: Tail-Wahrscheinlichkeiten ===
    ax1.plot(z, p_emp, label="Empirisch",
             color=COLORS["empirisch"], linestyle=LINESTYLES["empirisch"],
             marker=".", markersize=2, linewidth=0.8)

    ax1.plot(z, tail_comparison["P_normal"], label="Normalverteilung Φ(Z)",
             color=COLORS["normal"], linestyle=LINESTYLES["normal"])

    ax1.plot(z, tail_comparison["P_welch_orig"],
             label="Welch original (a=−1.25, b=−1)",
             color=COLORS["welch_orig"], linestyle=LINESTYLES["welch_orig"])

    if has_recal:
        ax1.plot(z, tail_comparison["P_welch_recal"],
                 label="Welch rekalibriert (â, b̂)",
                 color=COLORS["welch_recal"], linestyle=LINESTYLES["welch_recal"])

    ax1.axvline(x=-3, color="grey", linestyle=":", alpha=0.6, linewidth=0.8)
    ax1.text(-3.05, ax1.get_ylim()[1] * 0.5, "Z = −3", color="grey",
             fontsize=11, ha="right", va="center", rotation=90)
    ax1.set_yscale("log")
    ax1.set_ylabel("P(Z ≤ z)")
    ax1.set_title(f"Tail-Wahrscheinlichkeiten — {instrument_name}")
    ax1.legend(loc="lower right", framealpha=0.9)
    ax1.text(-0.08, 1.02, "A", transform=ax1.transAxes,
             fontsize=17, fontweight="bold", va="bottom")

    # === Panel B: Absoluter Prognosefehler ===
    err_normal = np.abs(tail_comparison["P_normal"].values - p_emp)
    err_orig = np.abs(tail_comparison["P_welch_orig"].values - p_emp)

    ax2.plot(z, err_normal, label="Normalverteilung",
             color=COLORS["normal"], linestyle=LINESTYLES["normal"])
    ax2.plot(z, err_orig, label="Welch original",
             color=COLORS["welch_orig"], linestyle=LINESTYLES["welch_orig"])

    if has_recal:
        err_recal = np.abs(tail_comparison["P_welch_recal"].values - p_emp)
        ax2.plot(z, err_recal, label="Welch rekalibriert",
                 color=COLORS["welch_recal"], linestyle=LINESTYLES["welch_recal"])

    ax2.axvline(x=-3, color="grey", linestyle=":", alpha=0.6, linewidth=0.8)
    ax2.set_yscale("log")
    ax2.set_xlabel("Z-Score")
    ax2.set_ylabel("|P_Modell − P_emp|")
    ax2.legend(loc="lower right", framealpha=0.9)
    ax2.text(-0.08, 1.02, "B", transform=ax2.transAxes,
             fontsize=17, fontweight="bold", va="bottom")

    _save_figure(fig, f"{filename_prefix}_{instrument_name.lower().replace(' ', '_')}", figures_dir)
    return fig


def plot_tail_probability_panel(
    tail_comparisons: Dict[str, pd.DataFrame],
    figures_dir: Path,
    filename: str = "tail_prob_panel",
) -> plt.Figure:
    """4-Panel-Vergleich: Tail-Wahrscheinlichkeiten für alle Instrumente (2×2)."""
    _apply_thesis_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.subplots_adjust(hspace=0.22, wspace=0.25, top=0.88)
    
    instruments = list(tail_comparisons.keys())[:4]
    panel_labels = ["A", "B", "C", "D"]

    handles_legend = None
    for idx, (instrument, ax) in enumerate(zip(instruments, axes.flat)):
        tail_comparison = tail_comparisons[instrument]
        has_recal = "P_welch_recal" in tail_comparison.columns
        
        z = tail_comparison["Z"].values
        p_emp = tail_comparison["P_empirisch"].values
        
        ax.plot(z, p_emp, label="Empirisch",
                color=COLORS["empirisch"], linestyle=LINESTYLES["empirisch"],
                marker=".", markersize=2, linewidth=0.8)
        
        ax.plot(z, tail_comparison["P_normal"], label="Normalvert.",
                color=COLORS["normal"], linestyle=LINESTYLES["normal"])
        
        ax.plot(z, tail_comparison["P_welch_orig"], label="Welch orig.",
                color=COLORS["welch_orig"], linestyle=LINESTYLES["welch_orig"])
        
        if has_recal:
            ax.plot(z, tail_comparison["P_welch_recal"], label="Welch rekal.",
                    color=COLORS["welch_recal"], linestyle=LINESTYLES["welch_recal"])
        
        ax.axvline(x=-3, color="grey", linestyle=":", alpha=0.6, linewidth=0.8)
        ax.set_yscale("log")
        ax.set_xlabel("Z-Score")
        ax.set_ylabel("P(Z ≤ z)")
        ax.set_title(f"{instrument}")
        ax.text(-0.12, 1.02, panel_labels[idx], transform=ax.transAxes,
                fontsize=17, fontweight="bold", va="bottom")

        if handles_legend is None:
            h, _ = ax.get_legend_handles_labels()
            handles_legend = h

    if handles_legend is not None:
        fig.legend(handles=handles_legend,
                   loc="upper center", bbox_to_anchor=(0.5, 0.97),
                   ncol=len(handles_legend), fontsize=14, framealpha=0.9, frameon=True)

    _save_figure(fig, filename, figures_dir)
    return fig


def plot_tail_error_panel(
    tail_comparisons: Dict[str, pd.DataFrame],
    figures_dir: Path,
    filename: str = "tail_error_panel",
) -> plt.Figure:
    """4-Panel: Absoluter Prognosefehler |P_Modell − P_emp| für alle Instrumente (2×2).

    Ergänzt plot_tail_probability_panel(): Der Log-Plot der Wahrscheinlichkeiten
    komprimiert Abstände optisch. Dieses Panel macht die RMSE-Unterschiede
    zwischen Normal, Welch original und Welch rekalibriert direkt sichtbar.
    """
    _apply_thesis_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.subplots_adjust(hspace=0.28, wspace=0.25, top=0.88)

    instruments = list(tail_comparisons.keys())[:4]
    panel_labels = ["A", "B", "C", "D"]

    handles_legend = None
    for idx, (instrument, ax) in enumerate(zip(instruments, axes.flat)):
        tc = tail_comparisons[instrument]
        has_recal = "P_welch_recal" in tc.columns

        z = tc["Z"].values
        p_emp = tc["P_empirisch"].values

        err_normal = np.abs(tc["P_normal"].values - p_emp)
        err_orig = np.abs(tc["P_welch_orig"].values - p_emp)

        ax.plot(z, err_normal, label="Normalverteilung",
                color=COLORS["normal"], linestyle=LINESTYLES["normal"])
        ax.plot(z, err_orig, label="Welch original",
                color=COLORS["welch_orig"], linestyle=LINESTYLES["welch_orig"])

        if has_recal:
            err_recal = np.abs(tc["P_welch_recal"].values - p_emp)
            ax.plot(z, err_recal, label="Welch rekalibriert",
                    color=COLORS["welch_recal"], linestyle=LINESTYLES["welch_recal"])

        ax.axvline(x=-3, color="grey", linestyle=":", alpha=0.6, linewidth=0.8)
        ax.set_yscale("log")
        ax.set_xlabel("Z-Score")
        ax.set_ylabel("|P_Modell − P_emp|")
        ax.set_title(f"{instrument}")
        ax.text(-0.12, 1.02, panel_labels[idx], transform=ax.transAxes,
                fontsize=17, fontweight="bold", va="bottom")

        if handles_legend is None:
            h, _ = ax.get_legend_handles_labels()
            handles_legend = h

    if handles_legend is not None:
        fig.legend(handles=handles_legend,
                   loc="upper center", bbox_to_anchor=(0.5, 0.97),
                   ncol=len(handles_legend), fontsize=14, framealpha=0.9, frameon=True)

    _save_figure(fig, filename, figures_dir)
    return fig


# ---------------------------------------------------------------------------
# Plot 2: Regressions-Scatterplot log(-Z) vs. Ẑ'
# ---------------------------------------------------------------------------

def plot_regression_scatter(
    z_tail: np.ndarray,
    z_prime_empirical: np.ndarray,
    a_hat: float,
    b_hat: float,
    instrument_name: str,
    figures_dir: Path,
    filename_prefix: str = "regression_scatter",
) -> plt.Figure:
    """Scatterplot log(−Z) vs. Ẑ' mit OLS- und Welch-Originalgeraden (vgl. Thesis §4.3)."""
    _apply_thesis_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    log_neg_z = np.log(-z_tail)

    # Empirische Punkte
    ax.scatter(log_neg_z, z_prime_empirical, s=8, alpha=0.5,
               color=COLORS["empirisch"], label="Empirisch", zorder=2)

    # Sortierte x-Werte für glatte Linien
    x_line = np.linspace(log_neg_z.min(), log_neg_z.max(), 200)

    # Welch original: Z' = -1.25 - 1·log(-Z)
    ax.plot(x_line, -1.25 + (-1.0) * x_line,
            color=COLORS["welch_orig"], linestyle=LINESTYLES["welch_orig"],
            label="Welch original (−1.25 − log(−Z))", zorder=3)

    # OLS-Regressionsgerade: Z' = â + b̂·log(-Z)
    ax.plot(x_line, a_hat + b_hat * x_line,
            color=COLORS["welch_recal"], linestyle="-", linewidth=2,
            label=f"OLS: {a_hat:.3f} + {b_hat:.3f}·log(−Z)", zorder=4)

    ax.set_xlabel("log(−Z)  [grössere Werte → extremere Verluste]")
    ax.set_ylabel("Ẑ' = Φ⁻¹(F̂(Z))")
    ax.set_title(f"Regression — {instrument_name} (nur linker Tail: Z < 0)")
    ax.legend(loc="lower left", framealpha=0.9)

    _save_figure(fig, f"{filename_prefix}_{instrument_name.lower().replace(' ', '_')}", figures_dir)
    return fig


def plot_regression_scatter_panel(
    all_results: Dict[str, Dict],
    figures_dir: Path,
    filename: str = "regression_scatter_panel",
) -> plt.Figure:
    """4-Panel-Vergleich: Regressions-Scatter für alle Instrumente (2×2)."""
    from .core import compute_z_prime_empirical
    
    _apply_thesis_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.subplots_adjust(hspace=0.22, wspace=0.25, top=0.88)
    
    instruments = list(all_results.keys())[:4]
    panel_labels = ["A", "B", "C", "D"]
    
    handles_legend = None
    for idx, (instrument, ax) in enumerate(zip(instruments, axes.flat)):
        analysis_results = all_results[instrument]["analysis"]
        
        z_tail = analysis_results["tail_comparison"]["Z"].values
        n_total = analysis_results["descriptives"]["n_total"]
        z_prime_emp = compute_z_prime_empirical(np.sort(z_tail), n_total)
        ci = analysis_results["ci_results"]
        a_hat, b_hat = ci["a_hat"], ci["b_hat"]
        
        log_neg_z = np.log(-np.sort(z_tail))
        
        # Empirische Punkte
        ax.scatter(log_neg_z, z_prime_emp, s=6, alpha=0.5,
                   color=COLORS["empirisch"], label="Empirisch", zorder=2)
        
        # Sortierte x-Werte für glatte Linien
        x_line = np.linspace(log_neg_z.min(), log_neg_z.max(), 200)
        
        # Welch original: Z' = -1.25 - 1·log(-Z)
        ax.plot(x_line, -1.25 + (-1.0) * x_line,
                color=COLORS["welch_orig"], linestyle=LINESTYLES["welch_orig"],
                label="Welch orig.", zorder=3)
        
        # OLS-Regressionsgerade: Z' = â + b̂·log(-Z)
        ax.plot(x_line, a_hat + b_hat * x_line,
                color=COLORS["welch_recal"], linestyle="-", linewidth=1.5,
                label="OLS-Regression", zorder=4)
        
        ax.set_xlabel("log(−Z)")
        ax.set_ylabel("Ẑ'")
        ax.set_title(f"{instrument} (linker Tail)")
        ax.text(-0.12, 1.02, panel_labels[idx], transform=ax.transAxes,
                fontsize=17, fontweight="bold", va="bottom")

        if handles_legend is None:
            h, _ = ax.get_legend_handles_labels()
            handles_legend = h
    
    if handles_legend is not None:
        fig.legend(handles=handles_legend,
                   loc="upper center", bbox_to_anchor=(0.5, 0.97),
                   ncol=len(handles_legend), fontsize=14, framealpha=0.9, frameon=True)

    _save_figure(fig, filename, figures_dir)
    return fig


# ---------------------------------------------------------------------------
# Plot 3: Subsample Out-of-Sample-Vergleich
# ---------------------------------------------------------------------------

def plot_subsample_comparison(
    subsample_results: Dict,
    instrument_name: str,
    figures_dir: Path,
    filename_prefix: str = "subsample",
) -> plt.Figure:
    """Balkendiagramm: OOS-RMSE für Normal, Welch original und Welch rekalibriert (vgl. Thesis §4.4)."""
    _apply_thesis_style()
    fig, ax = plt.subplots(figsize=(6, 4))

    errors = subsample_results["errors_oos"]
    has_daumenregel = "welch_daumenregel" in errors
    labels = ["Normalvert.", "Welch original", "Welch rekalibriert"]
    rmses = [
        errors["normal"]["RMSE"],
        errors["welch_orig"]["RMSE"],
        errors["welch_recal"]["RMSE"],
    ]
    colors = [COLORS["normal"], COLORS["welch_orig"], COLORS["welch_recal"]]
    if has_daumenregel:
        labels.append("CH-Daumenregel")
        rmses.append(errors["welch_daumenregel"]["RMSE"])
        colors.append(COLORS["welch_daumenregel"])

    bars = ax.bar(labels, rmses, color=colors, edgecolor="black", linewidth=0.5)

    # Werte über den Balken anzeigen
    for bar, rmse in zip(bars, rmses):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                f"{rmse:.4f}", ha="center", va="bottom", fontsize=12)

    test_period = subsample_results["test_period"]
    ax.set_ylabel("RMSE (Tail-Wahrscheinlichkeiten)")
    ax.set_title(f"Out-of-Sample RMSE — {instrument_name}\n"
                 f"Testzeitraum: {test_period[0]} bis {test_period[1]}")

    _save_figure(fig, f"{filename_prefix}_{instrument_name.lower().replace(' ', '_')}", figures_dir)
    return fig


def plot_subsample_comparison_panel(
    all_results: Dict[str, Dict],
    figures_dir: Path,
    filename: str = "subsample_panel",
) -> plt.Figure:
    """4-Panel-Vergleich: Out-of-Sample RMSE für alle Instrumente (2×2)."""
    _apply_thesis_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.subplots_adjust(hspace=0.38, wspace=0.25)
    
    instruments = list(all_results.keys())[:4]
    panel_labels = ["A", "B", "C", "D"]
    
    for idx, (instrument, ax) in enumerate(zip(instruments, axes.flat)):
        robustness_results = all_results[instrument]["robustness"]
        
        if "subsample" not in robustness_results:
            ax.text(0.5, 0.5, "Keine Subsample-Daten", 
                   ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{instrument}")
            continue
        
        subsample_results = robustness_results["subsample"]
        errors = subsample_results["errors_oos"]
        has_daumenregel = "welch_daumenregel" in errors

        labels = ["Normalvert.", "Welch original", "Welch rekal."]
        rmses = [
            errors["normal"]["RMSE"],
            errors["welch_orig"]["RMSE"],
            errors["welch_recal"]["RMSE"],
        ]
        colors = [COLORS["normal"], COLORS["welch_orig"], COLORS["welch_recal"]]
        if has_daumenregel:
            labels.append("CH-Daumenregel")
            rmses.append(errors["welch_daumenregel"]["RMSE"])
            colors.append(COLORS["welch_daumenregel"])
        
        bars = ax.bar(labels, rmses, color=colors, edgecolor="black", linewidth=0.5)
        
        # Y-Achsen-Limit anpassen: 18% Platz über dem höchsten Balken für Text
        max_rmse = max(rmses)
        ax.set_ylim(0, max_rmse * 1.18)
        
        # Werte über den Balken anzeigen
        for bar, rmse in zip(bars, rmses):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + max_rmse * 0.02,
                    f"{rmse:.4f}", ha="center", va="bottom", fontsize=12)
        
        test_period = subsample_results["test_period"]
        ax.set_ylabel("RMSE")
        ax.set_title(f"{instrument}\n(Test: {test_period[0]}–{test_period[1]})")
        ax.tick_params(axis='x', rotation=15)
        ax.text(-0.12, 1.02, panel_labels[idx], transform=ax.transAxes,
                fontsize=17, fontweight="bold", va="bottom")
    
    _save_figure(fig, filename, figures_dir)
    return fig


# ---------------------------------------------------------------------------
# Plot 4: Schwellenwert-Sensitivität
# ---------------------------------------------------------------------------

def plot_threshold_sensitivity(
    sensitivity_df: pd.DataFrame,
    instrument_name: str,
    figures_dir: Path,
    filename_prefix: str = "threshold_sens",
) -> plt.Figure:
    """â, b̂ (±SE) über Quantilschwellen mit Welch-Referenzlinien (vgl. Thesis §4.5)."""
    _apply_thesis_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    quantiles = sensitivity_df["Quantil"].values
    x = np.arange(len(quantiles))

    # â mit Fehlerbalken
    ax1.errorbar(x, sensitivity_df["a_hat"], yerr=sensitivity_df["se_a"],
                 fmt="o-", color=COLORS["welch_recal"], capsize=4, label="â ± SE")
    ax1.axhline(y=-1.25, color=COLORS["welch_orig"], linestyle="--",
                label="Welch original (−1.25)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(quantiles)
    ax1.set_xlabel("Tail-Quantil")
    ax1.set_ylabel("â (Intercept)")
    ax1.legend()
    ax1.set_title("Intercept â")

    # b̂ mit Fehlerbalken
    ax2.errorbar(x, sensitivity_df["b_hat"], yerr=sensitivity_df["se_b"],
                 fmt="s-", color=COLORS["welch_recal"], capsize=4, label="b̂ ± SE")
    ax2.axhline(y=-1.0, color=COLORS["welch_orig"], linestyle="--",
                label="Welch original (−1.0)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(quantiles)
    ax2.set_xlabel("Tail-Quantil")
    ax2.set_ylabel("b̂ (Steigung)")
    ax2.legend()
    ax2.set_title("Steigung b̂")

    fig.tight_layout()

    _save_figure(fig, f"{filename_prefix}_{instrument_name.lower().replace(' ', '_')}", figures_dir)
    return fig


# ---------------------------------------------------------------------------
# Plot 5: Renditeverteilung mit Tail-Hervorhebung
# ---------------------------------------------------------------------------

def plot_return_distribution_tails(
    returns: np.ndarray,
    tail_quantile: float,
    instrument_name: str,
    figures_dir: Path,
    filename_prefix: str = "return_dist",
    bins: int = 100,
) -> plt.Figure:
    """Renditehistogramm mit hervorgehobenem Tail und Normalverteilungs-Overlay (vgl. Thesis §4.1)."""
    _apply_thesis_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    threshold = np.quantile(returns, tail_quantile)

    # Histogramm: Hauptverteilung
    ax.hist(returns[returns > threshold], bins=bins, density=True,
            color=COLORS["empirisch"], alpha=0.6, label="Renditen")

    # Histogramm: Tail-Bereich
    ax.hist(returns[returns <= threshold], bins=max(bins // 4, 10), density=True,
            color=COLORS["welch_recal"], alpha=0.7,
            label=f"Linker Tail (≤ {tail_quantile:.0%}-Quantil)")

    # Normalverteilungs-Overlay
    mu, sigma = np.mean(returns), np.std(returns, ddof=1)
    x_grid = np.linspace(returns.min(), returns.max(), 500)
    from scipy.stats import norm
    ax.plot(x_grid, norm.pdf(x_grid, mu, sigma),
            color=COLORS["normal"], linestyle="--", linewidth=1.5,
            label="Normalverteilung")

    ax.axvline(x=threshold, color="black", linestyle=":", alpha=0.7,
               label=f"Schwelle: {threshold:.4f}")

    ax.set_xlabel("Log-Rendite")
    ax.set_ylabel("Dichte")
    ax.set_title(f"Renditeverteilung — {instrument_name}")
    ax.legend()

    _save_figure(fig, f"{filename_prefix}_{instrument_name.lower().replace(' ', '_')}", figures_dir)
    return fig


# ---------------------------------------------------------------------------
# Plot 6: Schwellenwert-Sensitivitäts-Panel (alle Instrumente)
# ---------------------------------------------------------------------------

def plot_threshold_sensitivity_panel(
    sensitivity_dfs: Dict[str, pd.DataFrame],
    figures_dir: Path,
    filename: str = "threshold_sens_panel",
) -> plt.Figure:
    """4×2-Panel: â (links) und b̂ (rechts) je Instrument über Quantil-Schwellen.

    Konsolidiert die vier separaten Schwellenwert-Sensitivitätsplots zu einer
    einzigen Übersicht. Zeilen = Instrumente (SPI TR, Roche, UBS, Nestlé),
    Spalten = {Intercept â, Steigung b̂}. Welch-Originalwerte als
    horizontale Referenzlinie.
    """
    _apply_thesis_style()
    instruments = list(sensitivity_dfs.keys())[:4]
    n_inst = len(instruments)

    fig, axes = plt.subplots(n_inst, 2, figsize=(11, 2.6 * n_inst), sharex=True)
    fig.subplots_adjust(hspace=0.25, wspace=0.22, top=0.88)

    # Spaltenweise gemeinsame y-Limits für bessere Vergleichbarkeit
    a_min = min(df["a_hat"].min() - df["se_a"].max() for df in sensitivity_dfs.values())
    a_max = max(df["a_hat"].max() + df["se_a"].max() for df in sensitivity_dfs.values())
    b_min = min(df["b_hat"].min() - df["se_b"].max() for df in sensitivity_dfs.values())
    b_max = max(df["b_hat"].max() + df["se_b"].max() for df in sensitivity_dfs.values())
    a_pad = 0.02 * (a_max - a_min)
    b_pad = 0.02 * (b_max - b_min)

    handles_legend = None
    for row_idx, instrument in enumerate(instruments):
        df = sensitivity_dfs[instrument]
        quantiles = df["Quantil"].values
        x = np.arange(len(quantiles))

        ax_a = axes[row_idx, 0] if n_inst > 1 else axes[0]
        ax_b = axes[row_idx, 1] if n_inst > 1 else axes[1]

        # Intercept â
        ax_a.errorbar(x, df["a_hat"], yerr=df["se_a"],
                      fmt="o-", color=COLORS["welch_recal"],
                      linewidth=1.8, capsize=4, markersize=6,
                      label=r"$\hat{a}$ ± SE")
        ax_a.axhline(y=-1.25, color=COLORS["welch_orig"],
                     linestyle="--", linewidth=1.2,
                     label="Welch original (−1.25)")
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(quantiles)
        ax_a.set_ylabel(rf"{instrument}" + "\n" + r"$\hat{a}$")
        ax_a.set_ylim(a_min - a_pad, a_max + a_pad)
        if row_idx == 0:
            ax_a.set_title(r"Intercept $\hat{a}$")
        if row_idx == n_inst - 1:
            ax_a.set_xlabel("Tail-Quantil")

        # Steigung b̂
        ax_b.errorbar(x, df["b_hat"], yerr=df["se_b"],
                      fmt="s-", color=COLORS["welch_recal"],
                      linewidth=1.8, capsize=4, markersize=6,
                      label=r"$\hat{b}$ ± SE")
        ax_b.axhline(y=-1.0, color=COLORS["welch_orig"],
                     linestyle="--", linewidth=1.2,
                     label="Welch original (−1.0)")
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(quantiles)
        ax_b.set_ylabel(r"$\hat{b}$")
        ax_b.set_ylim(b_min - b_pad, b_max + b_pad)
        if row_idx == 0:
            ax_b.set_title(r"Steigung $\hat{b}$")
            h_a, _ = ax_a.get_legend_handles_labels()
            h_b, _ = ax_b.get_legend_handles_labels()
            handles_legend = h_a + h_b
        if row_idx == n_inst - 1:
            ax_b.set_xlabel("Tail-Quantil")

    if handles_legend is not None:
        fig.legend(handles=handles_legend,
                   loc="upper center", bbox_to_anchor=(0.5, 0.97),
                   ncol=len(handles_legend), fontsize=14, framealpha=0.9, frameon=True)

    _save_figure(fig, filename, figures_dir)
    return fig


# ---------------------------------------------------------------------------
# Plot 7: Renditeverteilung (Panel über alle Instrumente)
# ---------------------------------------------------------------------------

def plot_return_distribution_panel(
    returns_by_instrument: Dict[str, np.ndarray],
    excess_kurtosis_by_instrument: Optional[Dict[str, float]],
    figures_dir: Path,
    filename: str = "return_dist_panel",
    bins: int = 80,
) -> plt.Figure:
    """2×2-Panel: Histogramme der standardisierten Tagesrenditen mit Normaldichte.

    Zeigt die Fat-Tails: empirische Histogramme (blau) gegenüber der
    Standardnormaldichte (orange, gestrichelt). Excess-Kurtosis je Panel
    als Annotation.
    """
    _apply_thesis_style()
    instruments = list(returns_by_instrument.keys())[:4]
    panel_labels = ["A", "B", "C", "D"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.subplots_adjust(hspace=0.28, wspace=0.25, top=0.85)

    handles_legend = None
    for idx, (instrument, ax) in enumerate(zip(instruments, axes.flat)):
        r = np.asarray(returns_by_instrument[instrument], dtype=float)
        r = r[~np.isnan(r)]
        # Standardisieren — vergleichbare Skala über Instrumente hinweg
        z = (r - r.mean()) / r.std(ddof=1)

        # Clip Histogramm-Bereich auf [-8, 8] für Lesbarkeit (Tails sichtbar)
        z_plot = z[(z >= -8) & (z <= 8)]
        hist = ax.hist(z_plot, bins=bins, density=True,
                       color=COLORS["empirisch"], alpha=0.6,
                       edgecolor="white", linewidth=0.3, label="Empirisch (Z)")

        # Normaldichte-Overlay
        x_grid = np.linspace(-8, 8, 500)
        (line_norm,) = ax.plot(x_grid, stats.norm.pdf(x_grid),
                               color=COLORS["normal"], linestyle=LINESTYLES["normal"],
                               linewidth=1.8, label=r"$\mathcal{N}(0,1)$")

        # Tail-Schwellen markieren
        ax.axvline(x=-3, color="grey", linestyle=":", alpha=0.6, linewidth=0.8)
        ax.axvline(x=3, color="grey", linestyle=":", alpha=0.6, linewidth=0.8)

        # Excess-Kurtosis-Annotation
        if excess_kurtosis_by_instrument is not None:
            exc = excess_kurtosis_by_instrument.get(instrument)
            if exc is not None:
                ax.text(0.5, 0.05,
                        f"Exzess-Kurtosis = {exc:.2f}",
                        transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=12,
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="white", alpha=0.85,
                                  edgecolor="grey", linewidth=0.5))

        ax.set_xlim(-8, 8)
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 1.0)
        ax.set_xlabel("Standardisierte Rendite Z")
        ax.set_ylabel("Dichte (log)")
        ax.set_title(f"{instrument}")
        ax.text(-0.10, 1.02, panel_labels[idx], transform=ax.transAxes,
                fontsize=17, fontweight="bold", va="bottom")

        # Handles für Figure-Legende sammeln (nur einmal)
        if handles_legend is None:
            from matplotlib.patches import Patch
            patch_emp = Patch(color=COLORS["empirisch"], alpha=0.6,
                              label="Empirisch (Z)")
            handles_legend = [patch_emp, line_norm]

    # Gemeinsame Figure-Legende oben mittig — einmalig erklärt.
    if handles_legend is not None:
        fig.legend(handles=handles_legend,
                   loc="upper center", bbox_to_anchor=(0.5, 0.965),
                   ncol=2, fontsize=14, framealpha=0.9, frameon=True)

    _save_figure(fig, filename, figures_dir)
    return fig


# ---------------------------------------------------------------------------
# Plot 8: Q-Q-Plot gegen Standardnormalverteilung (Panel)
# ---------------------------------------------------------------------------

def plot_qq_normal_panel(
    returns_by_instrument: Dict[str, np.ndarray],
    figures_dir: Path,
    filename: str = "qq_normal_panel",
) -> plt.Figure:
    """2×2-Panel: Q-Q-Plot der standardisierten Renditen gegen N(0,1).

    Theoretische Quantile (x) vs. empirische Quantile (y). Eine 45°-Linie
    repräsentiert perfekte Normalität. Abweichungen an den Tail-Enden
    visualisieren Fat-Tails direkt.
    """
    _apply_thesis_style()
    instruments = list(returns_by_instrument.keys())[:4]
    panel_labels = ["A", "B", "C", "D"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.subplots_adjust(hspace=0.28, wspace=0.25, top=0.88)

    # Globale Achsengrenzen vorab berechnen — symmetrisch für beide Achsen,
    # damit die 45°-Referenzlinie auch visuell bei 45° liegt.
    # Einzelne Fat-Tail-Ausreisser werden per 99.9-Perzentil gekappt, sodass
    # die x-Achse nicht aufgebläht wird und das Streudiagramm komprimiert wirkt.
    quantiles_cache = {}
    theor_bound = -np.inf
    all_emp_abs = []
    for instrument in instruments:
        r = np.asarray(returns_by_instrument[instrument], dtype=float)
        r = r[~np.isnan(r)]
        z = (r - r.mean()) / r.std(ddof=1)
        n = len(z)
        p = np.arange(1, n + 1) / (n + 1)
        theor_q = stats.norm.ppf(p)
        emp_q = np.sort(z)
        quantiles_cache[instrument] = (theor_q, emp_q)
        theor_bound = max(theor_bound, abs(theor_q.min()), theor_q.max())
        all_emp_abs.extend(np.abs(emp_q).tolist())

    # Symmetrisches Bound: mind. theoretischer Bereich, max. 99.9-Perzentil der emp. |Z|
    emp_bound = np.percentile(all_emp_abs, 99.9)
    bound = max(theor_bound, emp_bound)

    handles_legend = None
    for idx, (instrument, ax) in enumerate(zip(instruments, axes.flat)):
        theor_q, emp_q = quantiles_cache[instrument]

        ax.scatter(theor_q, emp_q, s=4, alpha=0.4,
                   color=COLORS["empirisch"], label="Empirische Quantile",
                   edgecolors="none")

        # 45°-Referenzlinie: symmetrische Achse → visuell exakt 45°
        ax.plot([-bound, bound], [-bound, bound],
                color=COLORS["normal"], linestyle=LINESTYLES["normal"],
                linewidth=1.5, label="45°: $\\mathcal{N}(0,1)$")

        ax.set_xlim(-bound, bound)
        ax.set_ylim(-bound, bound)

        ax.set_xlabel("Theoretische Quantile $\\Phi^{-1}$")
        ax.set_ylabel("Empirische Quantile (Z)")
        ax.set_title(f"{instrument}")
        ax.text(-0.12, 1.02, panel_labels[idx], transform=ax.transAxes,
                fontsize=17, fontweight="bold", va="bottom")

        if handles_legend is None:
            h, _ = ax.get_legend_handles_labels()
            handles_legend = h

    if handles_legend is not None:
        fig.legend(handles=handles_legend,
                   loc="upper center", bbox_to_anchor=(0.5, 0.97),
                   ncol=len(handles_legend), fontsize=14, framealpha=0.9, frameon=True)

    _save_figure(fig, filename, figures_dir)
    return fig


# ---------------------------------------------------------------------------
# Plot 9: Bootstrap-Dichten von (â, b̂)
# ---------------------------------------------------------------------------

def plot_bootstrap_density_panel(
    bootstrap_samples: Dict[str, Dict[str, np.ndarray]],
    figures_dir: Path,
    filename: str = "bootstrap_density_panel",
) -> plt.Figure:
    """4×2-Panel: Histogramm der Bootstrap-Replikate von â und b̂ je Instrument.

    Args:
        bootstrap_samples: Dict instrument -> {"a_boot", "b_boot",
            "ci_a_lower", "ci_a_upper", "ci_b_lower", "ci_b_upper",
            "a_hat", "b_hat"}.

    Visualisiert die Bootstrap-Streuung der Punktschätzer mitsamt
    95 %-Perzentil-KI (vertikale schwarze Linien) und Welchs Originalwerten
    (vertikale grüne Strichlinien).
    """
    _apply_thesis_style()
    instruments = list(bootstrap_samples.keys())[:4]
    n_inst = len(instruments)

    fig, axes = plt.subplots(n_inst, 2, figsize=(11, 2.6 * n_inst))
    # Etwas mehr Top-Margin für den figure-weiten Legenden-Header.
    fig.subplots_adjust(hspace=0.5, wspace=0.22, top=0.85)

    handles_legend = None
    for row_idx, instrument in enumerate(instruments):
        d = bootstrap_samples[instrument]
        ax_a = axes[row_idx, 0] if n_inst > 1 else axes[0]
        ax_b = axes[row_idx, 1] if n_inst > 1 else axes[1]

        for ax, key, welch_val, label in [
            (ax_a, "a", -1.25, r"$\hat{a}$"),
            (ax_b, "b", -1.0, r"$\hat{b}$"),
        ]:
            samples = np.asarray(d[f"{key}_boot"])
            samples = samples[~np.isnan(samples)]
            ci_lo = float(d[f"ci_{key}_lower"])
            ci_hi = float(d[f"ci_{key}_upper"])
            point = float(d[f"{key}_hat"])

            ax.hist(samples, bins=60, density=True,
                    color=COLORS["empirisch"], alpha=0.7,
                    edgecolor="white", linewidth=0.3)

            # Vertikale Linien: KI-Grenzen, Punktschätzer, Welch-Original.
            line_ci = ax.axvline(ci_lo, color="black", linestyle="-",
                                 linewidth=1.3, label="95 %-KI")
            ax.axvline(ci_hi, color="black", linestyle="-", linewidth=1.3)
            line_point = ax.axvline(point, color=COLORS["welch_recal"],
                                    linestyle=":", linewidth=1.5,
                                    label="Punktschätzer")
            in_ci = ci_lo <= welch_val <= ci_hi
            line_welch = ax.axvline(welch_val, color=COLORS["welch_orig"],
                                    linestyle="--", linewidth=1.5,
                                    label="Welch original")

            # Numerische Werte als Textbox in der oberen linken Ecke
            # (klein, halbtransparent), damit die Verteilung nicht verdeckt wird.
            info = (f"KI: [{ci_lo:.3f}, {ci_hi:.3f}]\n"
                    f"Punkt: {point:.3f}\n"
                    f"Welch ({welch_val:+.2f}): "
                    + ("\u2713" if in_ci else "\u2717"))
            ax.text(0.02, 0.97, info,
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=11,
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor="white", alpha=0.88,
                              edgecolor="grey", linewidth=0.5))

            ax.set_xlabel(label)
            if key == "a":
                ax.set_ylabel(f"{instrument}\nDichte")
            if row_idx == 0:
                ax.set_title(label + " — Bootstrap-Verteilung")

            if handles_legend is None:
                handles_legend = [line_ci, line_point, line_welch]

    # Gemeinsame Figure-Legende oben mittig — Linientypen einmalig erklärt.
    if handles_legend is not None:
        fig.legend(handles=handles_legend,
                   loc="upper center", bbox_to_anchor=(0.5, 0.965),
                   ncol=3, fontsize=14, framealpha=0.9, frameon=True)

    _save_figure(fig, filename, figures_dir)
    return fig


# ---------------------------------------------------------------------------
# Plot 10: Methodik-Flussdiagramm
# ---------------------------------------------------------------------------

def plot_pipeline_diagram(
    figures_dir: Path,
    filename: str = "pipeline_diagram",
) -> plt.Figure:
    """Methodik-Flussdiagramm: Datenpipeline von Renditen bis Inferenz.

    Vier-stufige Pipeline (Standardisierung → Tail-Selektion → empirische
    CDF → OLS-Regression) mit zwei parallelen Inferenz-Schienen
    (HC3, Block-Bootstrap) und Train/Test-Split-Hinweis.
    """
    _apply_thesis_style()
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, color="#e8eef7", edge="#1f4e79", fontsize=12,
            weight="normal"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            linewidth=1.2, edgecolor=edge, facecolor=color)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text,
                ha="center", va="center",
                fontsize=fontsize, fontweight=weight, color="#1f1f1f",
                wrap=True)

    def arrow(x1, y1, x2, y2, color="#1f4e79"):
        ax.annotate("",
                    xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color=color,
                                    mutation_scale=14))

    # Hauptpipeline (waagerecht)
    box(0.2, 6.6, 1.7, 1.0,
        "Tagesrenditen\n$r_t = \\ln(P_t/P_{t-1})$",
        color="#fff7e6", edge="#cc7a00", weight="bold")
    box(2.2, 6.6, 1.7, 1.0,
        "Standardisierung\n$Z = (r-\\hat\\mu)/\\hat\\sigma$")
    box(4.2, 6.6, 1.7, 1.0,
        "Tail-Selektion\n10 %-Quantil")
    box(6.2, 6.6, 1.7, 1.0,
        "Empirische CDF\n$\\hat F(Z_i) = i/(N+1)$")
    box(8.2, 6.6, 1.7, 1.0,
        "OLS-Regression\n$Z' = a + b\\,\\log(-Z)$",
        color="#e6f4ea", edge="#2ca02c", weight="bold")

    # Pfeile zwischen den Boxen
    for xs in [(1.9, 2.2), (3.9, 4.2), (5.9, 6.2), (7.9, 8.2)]:
        arrow(xs[0], 7.1, xs[1], 7.1)

    # Inferenz-Stränge (zwei parallele Schienen)
    box(5.8, 4.0, 1.9, 1.0,
        "HC3-robuste\nStandardfehler",
        color="#f0e6f4", edge="#7b3294")
    box(8.0, 4.0, 1.9, 1.0,
        "Block-Bootstrap",
        color="#f0e6f4", edge="#7b3294")
    arrow(9.05, 6.6, 6.75, 5.0)
    arrow(9.05, 6.6, 8.95, 5.0)

    box(5.8, 2.5, 4.1, 1.0,
        "95 %-Konfidenzintervalle",
        color="#fdecea", edge="#d62728", weight="bold")
    arrow(6.75, 4.0, 6.85, 3.5)
    arrow(8.95, 4.0, 8.85, 3.5)

    # Train/Test-Split-Schiene
    box(0.2, 4.0, 5.0, 1.0,
        "Train/Test-Split (2000–2015 / 2016–2026):\n"
        r"OOS-RMSE der Tail-Wahrscheinlichkeiten")
    arrow(2.7, 6.6, 2.7, 5.0)
    arrow(2.7, 4.0, 2.7, 3.3)
    box(0.2, 2.3, 5.0, 1.0,
        "Out-of-Sample-Prognosegüte\n(Welch original / rekal. / CH-Daumenregel)",
        color="#e6f4ea", edge="#2ca02c", weight="bold")

    # Output-Box (zusammenführend)
    box(2.3, 0.4, 5.4, 1.2,
        "Ergebnisse: $\\hat a$, $\\hat b$, $R^2$, RMSE, KI;\n"
        "Beurteilung von Welchs Originalwerten",
        color="#fff7e6", edge="#cc7a00", weight="bold", fontsize=12)
    arrow(2.7, 2.3, 4.0, 1.6)
    arrow(7.85, 2.5, 6.0, 1.6)

    _save_figure(fig, filename, figures_dir)
    return fig


# ---------------------------------------------------------------------------
# Alle Plots generieren
# ---------------------------------------------------------------------------

def _generate_instrument_figures(
    instrument_name: str,
    returns: np.ndarray,
    analysis_results: Dict,
    robustness_results: Dict,
    figures_dir: Path,
) -> List[str]:
    """Generiert alle 5 Thesis-Plots für ein einzelnes Instrument (private helper)."""
    generated = []
    name_slug = instrument_name.lower().replace(" ", "_")

    # Plot 1: Tail-Wahrscheinlichkeiten
    plot_tail_probability_comparison(
        analysis_results["tail_comparison"], instrument_name, figures_dir)
    generated.append(f"tail_prob_{name_slug}")

    # Plot 2: Regressions-Scatterplot
    from .core import compute_z_prime_empirical
    z_tail = analysis_results["tail_comparison"]["Z"].values
    n_total = analysis_results["descriptives"]["n_total"]
    z_prime_emp = compute_z_prime_empirical(np.sort(z_tail), n_total)
    ci = analysis_results["ci_results"]
    plot_regression_scatter(
        np.sort(z_tail), z_prime_emp, ci["a_hat"], ci["b_hat"],
        instrument_name, figures_dir)
    generated.append(f"regression_scatter_{name_slug}")

    # Plot 3: Subsample OOS-Vergleich
    if "subsample" in robustness_results:
        plot_subsample_comparison(
            robustness_results["subsample"], instrument_name, figures_dir)
        generated.append(f"subsample_{name_slug}")

    # Plot 4: Schwellenwert-Sensitivität (per-Instrument): konsolidiert in
    # plot_threshold_sensitivity_panel (vgl. _generate_panel_figures); wird
    # hier nicht mehr separat erzeugt.

    # Plot 5: Renditeverteilung (per-Instrument): konsolidiert in
    # plot_return_distribution_panel (vgl. _generate_panel_figures); wird
    # hier nicht mehr separat erzeugt.

    return generated


def _generate_panel_figures(
    all_results: Dict[str, Dict],
    figures_dir: Path,
) -> List[str]:
    """Generiert aggregierte Panel-Plots über alle Instrumente (private helper)."""
    generated = []
    
    # 4-Panel: Tail-Wahrscheinlichkeiten aller Instrumente
    tail_comparisons = {
        instrument: results["analysis"]["tail_comparison"]
        for instrument, results in all_results.items()
    }
    plot_tail_probability_panel(tail_comparisons, figures_dir, filename="tail_prob_panel")
    generated.append("tail_prob_panel")

    # 4-Panel: Absoluter Prognosefehler aller Instrumente
    plot_tail_error_panel(tail_comparisons, figures_dir, filename="tail_error_panel")
    generated.append("tail_error_panel")
    
    # 4-Panel: Regressions-Scatter aller Instrumente
    plot_regression_scatter_panel(all_results, figures_dir, filename="regression_scatter_panel")
    generated.append("regression_scatter_panel")
    
    # 4-Panel: Subsample Out-of-Sample RMSE aller Instrumente
    plot_subsample_comparison_panel(all_results, figures_dir, filename="subsample_panel")
    generated.append("subsample_panel")

    # 4×2-Panel: Schwellenwert-Sensitivität (alle Instrumente)
    sensitivity_dfs = {
        instrument: results["robustness"]["threshold_sensitivity"]
        for instrument, results in all_results.items()
        if "threshold_sensitivity" in results.get("robustness", {})
    }
    if sensitivity_dfs:
        plot_threshold_sensitivity_panel(
            sensitivity_dfs, figures_dir, filename="threshold_sens_panel")
        generated.append("threshold_sens_panel")

    # 2×2-Panel: Renditeverteilungen (Histogramme + Normaldichte)
    returns_by_instrument = {
        instrument: results["returns"]
        for instrument, results in all_results.items()
        if "returns" in results
    }
    excess_kurt = {
        instrument: results["analysis"]["descriptives"].get("excess_kurtosis")
        for instrument, results in all_results.items()
        if "analysis" in results
    }
    if returns_by_instrument:
        plot_return_distribution_panel(
            returns_by_instrument, excess_kurt, figures_dir,
            filename="return_dist_panel")
        generated.append("return_dist_panel")

        # 2×2-Panel: Q-Q-Plots gegen N(0,1)
        plot_qq_normal_panel(
            returns_by_instrument, figures_dir, filename="qq_normal_panel")
        generated.append("qq_normal_panel")

    # 4×2-Panel: Bootstrap-Dichten von (â, b̂)
    bootstrap_samples = {}
    for instrument, results in all_results.items():
        boot = results.get("advanced", {}).get("bootstrap_block", {})
        if "a_boot_samples" in boot and "b_boot_samples" in boot:
            ci = results["analysis"]["ci_results"]
            bootstrap_samples[instrument] = {
                "a_boot": boot["a_boot_samples"],
                "b_boot": boot["b_boot_samples"],
                "ci_a_lower": boot["ci_a_percentile"][0],
                "ci_a_upper": boot["ci_a_percentile"][1],
                "ci_b_lower": boot["ci_b_percentile"][0],
                "ci_b_upper": boot["ci_b_percentile"][1],
                "a_hat": ci["a_hat"],
                "b_hat": ci["b_hat"],
            }
    if bootstrap_samples:
        plot_bootstrap_density_panel(
            bootstrap_samples, figures_dir,
            filename="bootstrap_density_panel")
        generated.append("bootstrap_density_panel")

    # Methodik-Flussdiagramm (statisches Diagramm, keine Daten nötig)
    plot_pipeline_diagram(figures_dir, filename="pipeline_diagram")
    generated.append("pipeline_diagram")

    return generated


def generate_all_figures(
    all_results: Dict[str, Dict],
    figures_dir: Path,
    instrument_data: Dict = None,
) -> List[str]:
    """Generiert alle Thesis-Plots.
    
    Args:
        all_results: Dict mit allen Instrumenten-Ergebnissen (instrument_name -> results)
        figures_dir: Ausgabeverzeichnis für Plots
        instrument_data: Optional, für inkrementelle Generierung pro Instrument.
                        Dict mit: {"name", "returns", "analysis", "robustness"}
    
    Returns:
        Liste der generierten Plot-Dateinamen
    """
    generated = []
    
    # Falls nur ein einzelnes Instrument übergeben wird (legacy/inkrementell)
    if instrument_data:
        plots = _generate_instrument_figures(
            instrument_name=instrument_data["name"],
            returns=instrument_data["returns"],
            analysis_results=instrument_data["analysis"],
            robustness_results=instrument_data["robustness"],
            figures_dir=figures_dir,
        )
        generated.extend(plots)
    
    # Alle Instrumente: Panel-Plots generieren
    if all_results:
        panel_plots = _generate_panel_figures(all_results, figures_dir)
        generated.extend(panel_plots)
    
    return generated
