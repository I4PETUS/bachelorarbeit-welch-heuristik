"""Entry Point: Orchestriert die Welch-Heuristik-Analyse für alle Instrumente.

Erzeugt sämtliche Thesis-Figuren in `thesis/figures/` und drei Zusammenfassungs-CSVs
in `output/`:

    welch_analysis_summary.csv
    robustness_threshold_sensitivity.csv
    robustness_plotting_position.csv

Aufruf vom Repo-Root (nach `pip install -e .`):

    python -m welch
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import run_instrument_analysis
from .figures import generate_all_figures
from .inference_advanced import run_advanced_inference
from .robustness import (
    plotting_position_sensitivity,
    robustness_summary,
    threshold_sensitivity,
)


# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output"
FIGURES_DIR = PROJECT_ROOT / "thesis" / "figures"

# Datenquelle: aufbereitete Stichprobendaten mit Log-Renditen.
# Standard: jüngste Datei unter data/processed/sample_instruments_returns_*.csv;
# überschreibbar via Umgebungsvariable WELCH_DATA_PATH.
DATA_GLOB = "sample_instruments_returns_*.csv"

# Instrument-Mapping: Instrument-Code → Anzeigename (für Plots und Tabellen)
INSTRUMENT_MAP = {
    ".SSHI": "SPI TR",
    "ROPC.S": "Roche",
    "UBSG.S": "UBS",
    "NESN.S": "Nestlé",
}

# Analyse-Parameter (vgl. Thesis §3.2)
TAIL_QUANTILE = 0.10            # Primär: 10%-Quantil als Tail-Schwelle
TAIL_QUANTILE_SECONDARY = 0.25  # Sekundär: 25%-Quantil als Sensitivitätscheck
CDF_METHOD = "weibull"          # Weibull-Plotting-Position, Embrechts et al. (1997)
SPLIT_DATE = "2015-12-31"       # Subsample-Trennung für OOS-Evaluation
BOOTSTRAP_B = 10_000            # Anzahl Bootstrap-Replikationen
RANDOM_STATE = 42               # Reproduzierbarkeit
ROBUSTNESS_QUANTILES = [0.05, 0.10, 0.15, 0.25]


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def _resolve_data_path() -> Path:
    """Gibt den Pfad zur Eingabe-CSV zurück.

    Priorität:
        1. Umgebungsvariable WELCH_DATA_PATH
        2. Jüngste Datei, die `DATA_GLOB` unter data/processed/ erfüllt
    """
    override = os.environ.get("WELCH_DATA_PATH")
    if override:
        return Path(override)

    candidates = sorted((PROJECT_ROOT / "data" / "processed").glob(DATA_GLOB))
    if not candidates:
        raise FileNotFoundError(
            f"Keine Datei passend zu '{DATA_GLOB}' unter data/processed/ gefunden. "
            "Bitte zuerst notebooks/01_data_acquisition.ipynb ausführen oder "
            "WELCH_DATA_PATH setzen."
        )
    return candidates[-1]


def _print_header(text: str, char: str = "=") -> None:
    print(char * 70)
    print(text)
    print(char * 70)


def _print_section(text: str) -> None:
    print(f"\n{'-' * 50}")
    print(text)
    print("-" * 50)


# ---------------------------------------------------------------------------
# Hauptfunktion
# ---------------------------------------------------------------------------

def main() -> dict:
    """Führt die gesamte Analyse durch und speichert alle Ergebnisse."""
    _print_header("Welch-Heuristik Analyse — Bachelorarbeit")

    data_path = _resolve_data_path()
    print(f"\nLade Daten: {data_path.name}")
    df = pd.read_csv(data_path, parse_dates=["Date"])
    print(f"   {len(df)} Zeilen, {df['Instrument'].nunique()} Instrumente")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    all_results: dict = {}
    summary_rows: list[dict] = []
    threshold_rows: list[pd.DataFrame] = []
    plotting_rows: list[pd.DataFrame] = []

    # --- Analyse pro Instrument -------------------------------------------
    for instrument_code, instrument_name in INSTRUMENT_MAP.items():
        _print_section(f"{instrument_name} ({instrument_code})")

        df_inst = df[df["Instrument"] == instrument_code].copy()
        returns = df_inst["Log_Return"].dropna().values
        print(f"   N = {len(returns)} Handelstage")

        # F1–F3: Kernanalyse
        print("   -> Kernanalyse (F1-F3)...")
        analysis_res = run_instrument_analysis(
            returns,
            tail_quantile=TAIL_QUANTILE,
            tail_quantile_secondary=TAIL_QUANTILE_SECONDARY,
            cdf_method=CDF_METHOD,
        )

        ci = analysis_res["ci_results"]
        ci_sec = analysis_res["ci_results_secondary"]
        print(
            f"   Primär ({TAIL_QUANTILE:.0%}): "
            f"a={ci['a_hat']:.4f}, b={ci['b_hat']:.4f}, R²={ci['R_squared']:.4f}"
        )
        print(
            f"   Sekundär ({TAIL_QUANTILE_SECONDARY:.0%}): "
            f"a={ci_sec['a_hat']:.4f}, b={ci_sec['b_hat']:.4f}, R²={ci_sec['R_squared']:.4f}"
        )

        t_val = analysis_res["student_t_validation"]
        print(
            f"   Student-t MLE: df={t_val['df']:.2f} -> "
            f"theor. a={t_val['theoretical_a']:.4f}, b={t_val['theoretical_b']:.4f}"
        )

        reg = analysis_res["regional_errors"]
        if "Z<-3" in reg:
            ext = reg["Z<-3"]
            recal_rmse = ext.get("welch_recal", {}).get("RMSE", float("nan"))
            print(
                f"   RMSE Z<-3: orig={ext['welch_orig']['RMSE']:.6f}, "
                f"recal={recal_rmse:.6f} (n={ext['welch_orig']['n']})"
            )

        # Block-Bootstrap-KI für (â, b̂)
        # Hinweis: Ergebnisse liegen in all_results[name]["advanced"]["bootstrap_block"];
        # werden aktuell NICHT in die CSVs geschrieben (bei Thesis-Integration ergänzen).
        print("   -> Block-Bootstrap...")
        advanced_res = run_advanced_inference(
            returns=returns,
            tail_quantile=TAIL_QUANTILE,
            B=BOOTSTRAP_B,
            cdf_method=CDF_METHOD,
            random_state=RANDOM_STATE,
        )

        # Robustheitschecks (Subsample)
        print("   -> Robustheitschecks...")
        robust_res = robustness_summary(
            df=df_inst,
            returns=returns,
            return_column="Log_Return",
            date_column="Date",
            split_date=SPLIT_DATE,
            tail_quantile=TAIL_QUANTILE,
            cdf_method=CDF_METHOD,
        )

        # Robustheits-Tabellen (Schwelle + Plotting-Position) — werden später
        # zu zwei Sammel-CSVs konkateniert.
        ts = threshold_sensitivity(returns, quantiles=ROBUSTNESS_QUANTILES)
        ts.insert(0, "Instrument", instrument_name)
        threshold_rows.append(ts)

        pp = plotting_position_sensitivity(returns, tail_quantile=TAIL_QUANTILE)
        pp.insert(0, "Instrument", instrument_name)
        plotting_rows.append(pp)

        # Plots
        print("   -> Generiere Plots...")
        generated_plots = generate_all_figures(
            all_results=None,
            figures_dir=FIGURES_DIR,
            instrument_data={
                "name": instrument_name,
                "returns": returns,
                "analysis": analysis_res,
                "robustness": robust_res,
            },
        )
        print(f"   {len(generated_plots)} Plots gespeichert in {FIGURES_DIR}")

        all_results[instrument_name] = {
            "returns": returns,
            "analysis": analysis_res,
            "advanced": advanced_res,
            "robustness": robust_res,
        }

        desc = analysis_res["descriptives"]
        errors = analysis_res["errors"]
        reg_errors = analysis_res["regional_errors"]
        rmse_ext_normal = reg_errors.get("Z<-3", {}).get("normal", {}).get("RMSE", np.nan)
        rmse_ext_orig = reg_errors.get("Z<-3", {}).get("welch_orig", {}).get("RMSE", np.nan)
        rmse_ext_recal = reg_errors.get("Z<-3", {}).get("welch_recal", {}).get("RMSE", np.nan)
        n_extreme = reg_errors.get("Z<-3", {}).get("welch_orig", {}).get("n", 0)

        # OOS-Evaluation (Train 2000-2015 / Test 2016-2026) inkl. Daumenregel-Variante
        sub = robust_res["subsample"]
        oos_err = sub["errors_oos"]
        oos_coefs_train = sub["coefficients_train"]

        summary_rows.append({
            "Instrument": instrument_name,
            "N": desc["n_total"],
            "N_tail": desc["n_tail"],
            "N_tail_secondary": desc["n_tail_secondary"],
            "Mean": desc["mean"],
            "Std": desc["std"],
            "Skewness": desc["skewness"],
            "Excess_Kurtosis": desc["excess_kurtosis"],
            "AR1_sq": desc["ar1_sq"],
            "LB_sq_pvalue": desc["lb_sq_pvalue"],
            # Primär (10%)
            "a_hat": ci["a_hat"],
            "se_a": ci["se_a"],
            "b_hat": ci["b_hat"],
            "se_b": ci["se_b"],
            "R2": ci["R_squared"],
            "ci_a_lower": ci["ci_a"][0],
            "ci_a_upper": ci["ci_a"][1],
            "ci_b_lower": ci["ci_b"][0],
            "ci_b_upper": ci["ci_b"][1],
            "welch_a_in_ci": ci["welch_a_in_ci"],
            "welch_b_in_ci": ci["welch_b_in_ci"],
            # Sekundär (25%)
            "a_hat_25": ci_sec["a_hat"],
            "b_hat_25": ci_sec["b_hat"],
            "R2_25": ci_sec["R_squared"],
            # Globaler RMSE (auf 10%-Tail)
            "RMSE_normal": errors["normal"]["RMSE"],
            "RMSE_welch_orig": errors["welch_orig"]["RMSE"],
            "RMSE_welch_recal": errors["welch_recal"]["RMSE"],
            # Globaler MAE (Mittelwert der Absolutfehler |P_pred - P_emp|)
            "MAE_normal": errors["normal"]["MAE"],
            "MAE_welch_orig": errors["welch_orig"]["MAE"],
            "MAE_welch_recal": errors["welch_recal"]["MAE"],
            # Median-Ratio P_pred / P_emp (>1 = Über-, <1 = Unterschätzung)
            "MedianRatio_normal": errors["normal"]["Median_Ratio"],
            "MedianRatio_welch_orig": errors["welch_orig"]["Median_Ratio"],
            "MedianRatio_welch_recal": errors["welch_recal"]["Median_Ratio"],
            # Regionsspezifischer RMSE (Extremtail Z<-3)
            "RMSE_ext_normal": rmse_ext_normal,
            "RMSE_ext_orig": rmse_ext_orig,
            "RMSE_ext_recal": rmse_ext_recal,
            "N_extreme": n_extreme,
            # Out-of-Sample-Evaluation (Train 2000-2015 / Test 2016-2026, vgl. Thesis §4.5.1)
            "oos_a_hat_train": oos_coefs_train["a_hat"],
            "oos_b_hat_train": oos_coefs_train["b_hat"],
            "oos_R2_train": oos_coefs_train["R2"],
            "RMSE_oos_normal": oos_err["normal"]["RMSE"],
            "RMSE_oos_welch_orig": oos_err["welch_orig"]["RMSE"],
            "RMSE_oos_welch_recal": oos_err["welch_recal"]["RMSE"],
            "RMSE_oos_welch_daumenregel": oos_err["welch_daumenregel"]["RMSE"],
            "MedRatio_oos_welch_orig": oos_err["welch_orig"]["Median_Ratio"],
            "MedRatio_oos_welch_recal": oos_err["welch_recal"]["Median_Ratio"],
            "MedRatio_oos_welch_daumenregel": oos_err["welch_daumenregel"]["Median_Ratio"],
            # Student-t-Validierung
            "student_t_df": t_val["df"],
            "student_t_a": t_val["theoretical_a"],
            "student_t_b": t_val["theoretical_b"],
            # Block-Bootstrap-KI für (â, b̂) — Politis & Romano (1994)
            "boot_a_se": advanced_res["bootstrap_block"]["a_boot_se"],
            "boot_b_se": advanced_res["bootstrap_block"]["b_boot_se"],
            "boot_ci_a_lower": advanced_res["bootstrap_block"]["ci_a_percentile"][0],
            "boot_ci_a_upper": advanced_res["bootstrap_block"]["ci_a_percentile"][1],
            "boot_ci_b_lower": advanced_res["bootstrap_block"]["ci_b_percentile"][0],
            "boot_ci_b_upper": advanced_res["bootstrap_block"]["ci_b_percentile"][1],
            "boot_welch_a_in_ci": advanced_res["bootstrap_block"]["welch_a_in_ci"],
            "boot_welch_b_in_ci": advanced_res["bootstrap_block"]["welch_b_in_ci"],
        })

    # --- Aggregierte Panel-Plots ------------------------------------------
    _print_section("Generiere Panel-Plots")
    panel_plots = generate_all_figures(all_results=all_results, figures_dir=FIGURES_DIR)
    print(f"   {len(panel_plots)} Panel-Plots gespeichert: {', '.join(panel_plots)}")

    # --- Zusammenfassungs-CSVs --------------------------------------------
    summary_df = pd.DataFrame(summary_rows)
    summary_path = OUTPUT_DIR / "welch_analysis_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nZusammenfassung gespeichert: {summary_path}")

    threshold_df = pd.concat(threshold_rows, ignore_index=True)
    threshold_path = OUTPUT_DIR / "robustness_threshold_sensitivity.csv"
    threshold_df.to_csv(threshold_path, index=False)
    print(f"Schwellenwert-Sensitivität gespeichert: {threshold_path}")

    plotting_df = pd.concat(plotting_rows, ignore_index=True)
    plotting_path = OUTPUT_DIR / "robustness_plotting_position.csv"
    plotting_df.to_csv(plotting_path, index=False)
    print(f"Plotting-Position-Sensitivität gespeichert: {plotting_path}")

    # --- Ergebnisübersicht -------------------------------------------------
    _print_header("ERGEBNISÜBERSICHT")
    print(summary_df.to_string(index=False, float_format="{:.4f}".format))
    print(f"\nAlle Plots:    {FIGURES_DIR}")
    print(f"Alle Tabellen: {OUTPUT_DIR}")
    print("Fertig.")

    return all_results


if __name__ == "__main__":
    main()
