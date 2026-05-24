"""Kernanalyse F1–F3: Tail-Vergleich, OLS-Regression (HC3) und Konfidenzintervalle."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from typing import Dict, Tuple, Optional

from .core import (
    welch_transform,
    welch_tail_prob,
    normal_tail_prob,
    compute_z_prime_empirical,
    standardize_returns,
    estimate_student_t_df,
    student_t_welch_coefficients,
)


# ---------------------------------------------------------------------------
# Deskriptive Serielle-Abhängigkeits-Statistiken
# ---------------------------------------------------------------------------

def compute_serial_dependence(
    returns: np.ndarray,
    lb_lags: int = 10,
) -> Dict[str, float]:
    """
    Quantifiziert Volatilitäts-Clustering via AR(1)-Autokorrelation
    und Ljung-Box-Test auf quadrierten Renditen.

    AR(1) von r_t² ist ein direktes Mass für Volatilitäts-Clustering:
    Werte nahe 1 signalisieren starke zeitliche Clusterung der Varianz
    (Cont, 2001; Engle, 1982). Der Ljung-Box-Test formalisiert dies
    als Hypothesentest (H0: keine serielle Korrelation bis Lag k).

    Args:
        returns: Array von Renditen.
        lb_lags: Anzahl Lags für Ljung-Box-Test (Standard: 10).

    Returns:
        Dict mit 'ar1_sq' (AR(1) von r_t²) und
        'lb_sq_pvalue' (LB-p-Wert auf r_t², Lag lb_lags).
    """
    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    r2 = returns ** 2

    # AR(1)-Autokorrelation der quadrierten Renditen
    ar1_sq = float(pd.Series(r2).autocorr(lag=1))

    # Ljung-Box-Test auf r_t² — Box & Pierce (1970), Ljung & Box (1978)
    lb_result = acorr_ljungbox(r2, lags=[lb_lags], return_df=True)
    lb_pvalue = float(lb_result["lb_pvalue"].iloc[0])

    return {
        "ar1_sq": ar1_sq,
        "lb_sq_pvalue": lb_pvalue,
        "lb_lags": lb_lags,
    }


# ---------------------------------------------------------------------------
# F1: Tail-Wahrscheinlichkeiten — Empirie vs. Normalverteilung vs. Welch
# ---------------------------------------------------------------------------

def compute_tail_comparison(
    z: np.ndarray,
    n_total: int,
    a: float = -1.25,
    b: float = -1.0,
    a_recal: Optional[float] = None,
    b_recal: Optional[float] = None,
) -> pd.DataFrame:
    """F1: Vergleicht empirische, Normal- und Welch-Tail-Wahrscheinlichkeiten (vgl. Thesis §3.2)."""
    z = np.sort(np.asarray(z, dtype=float))
    n_tail = len(z)
    ranks = np.arange(1, n_tail + 1)

    # Empirische Wahrscheinlichkeit: Weibull-Formel i/(N+1)
    # Embrechts et al. (1997), S. 187
    p_empirical = ranks / (n_total + 1)

    result = pd.DataFrame({
        "Z": z,
        "P_empirisch": p_empirical,
        "P_normal": normal_tail_prob(z),
        "P_welch_orig": welch_tail_prob(z, a, b),
    })

    if a_recal is not None and b_recal is not None:
        result["P_welch_recal"] = welch_tail_prob(z, a_recal, b_recal)

    return result


def compute_error_metrics(
    p_predicted: np.ndarray,
    p_empirical: np.ndarray,
) -> Dict[str, float]:
    """MAE, RMSE und Median-Ratio für prognostizierte vs. empirische Tail-Wahrscheinlichkeiten."""
    p_predicted = np.asarray(p_predicted, dtype=float)
    p_empirical = np.asarray(p_empirical, dtype=float)

    abs_errors = np.abs(p_predicted - p_empirical)
    mae = np.mean(abs_errors)
    rmse = np.sqrt(np.mean((p_predicted - p_empirical) ** 2))

    # Ratio nur für p_empirical > 0 berechnen (Division durch Null vermeiden)
    valid = p_empirical > 0
    ratios = p_predicted[valid] / p_empirical[valid]
    median_ratio = np.median(ratios) if np.any(valid) else np.nan

    return {"MAE": mae, "RMSE": rmse, "Median_Ratio": median_ratio}


def compute_regional_error_metrics(
    tail_comparison: pd.DataFrame,
    z_thresholds: list = [-2, -3],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Regionsspezifische Fehlermetriken: RMSE, MAE und Mean-Signed-Error
    getrennt nach Z-Regionen (moderat vs. extrem).

    Zeigt, wo jede Prognosevariante besser oder schlechter performt.
    Der globale RMSE kann die Extremtail-Performance verdecken, wenn
    moderate Beobachtungen dominieren (vgl. Welch, 2024, Table A1).

    Args:
        tail_comparison: DataFrame mit Spalten Z, P_empirisch, P_normal,
                         P_welch_orig, P_welch_recal.
        z_thresholds: Z-Schwellen zur Regionenaufteilung (Standard: [-2, -3]).

    Returns:
        Dict mit Struktur {region_label: {variant: {MAE, RMSE, Mean_Signed_Error, n}}}.
    """
    df = tail_comparison.copy()
    z_vals = df["Z"].values
    p_emp = df["P_empirisch"].values

    # Welche Varianten auswerten?
    variants = {"normal": "P_normal", "welch_orig": "P_welch_orig"}
    if "P_welch_recal" in df.columns:
        variants["welch_recal"] = "P_welch_recal"

    # Regionen definieren: alles, und pro Threshold z<t und z>=t
    regions = {"all": np.ones(len(z_vals), dtype=bool)}
    for t in sorted(z_thresholds):
        regions[f"Z<{t}"] = z_vals < t
        regions[f"Z>={t}"] = z_vals >= t

    results = {}
    for region_label, mask in regions.items():
        n_region = int(np.sum(mask))
        if n_region == 0:
            continue
        region_metrics = {}
        for var_name, col in variants.items():
            p_pred = df[col].values[mask]
            p_emp_r = p_emp[mask]
            errors = p_pred - p_emp_r
            region_metrics[var_name] = {
                "RMSE": float(np.sqrt(np.mean(errors ** 2))),
                "MAE": float(np.mean(np.abs(errors))),
                # Mean Signed Error: Vorzeichen zeigt systematische Über-/Unterschätzung
                "Mean_Signed_Error": float(np.mean(errors)),
                "n": n_region,
            }
        results[region_label] = region_metrics

    return results


# ---------------------------------------------------------------------------
# F2: OLS-Regression der generalisierten Form
# ---------------------------------------------------------------------------

def run_ols_regression(
    z_tail: np.ndarray,
    n_total: int,
    cdf_method: str = "weibull",
) -> sm.regression.linear_model.RegressionResultsWrapper:
    """F2: OLS-Regression Ẑ' = a + b·log(−Z) mit HC3-robusten SE — Welch (2024), MacKinnon & White (1985)."""
    
    z_tail = np.sort(np.asarray(z_tail, dtype=float))
    
    # Validierung: Alle Z-Werte müssen negativ sein
    if np.any(z_tail >= 0):
        raise ValueError(
            f"run_ols_regression: z_tail enthält {np.sum(z_tail >= 0)} nicht-negative Werte. "
            "Welch-Transformation nur für Z < 0 definiert (linker Tail)."
        )

    # Abhängige Variable: Ẑ' = Φ⁻¹(F̂(Z))
    # Empirische CDF via Weibull-Formel (Standard) oder Hazen (Robustheitscheck)
    z_prime_emp = compute_z_prime_empirical(z_tail, n_total, method=cdf_method)

    # Regressor: log(-Z) — Welch (2024), generalisierte Form
    log_neg_z = np.log(-z_tail)

    # OLS mit Konstante: Ẑ' = a + b · log(-Z) + ε
    X = sm.add_constant(log_neg_z)
    model = sm.OLS(z_prime_emp, X)

    # HC3-robuste Standardfehler — MacKinnon & White (1985)
    # HC3 hat bessere Finite-Sample-Eigenschaften als HC0/HC1
    # (Long & Ervin, 2000)
    results = model.fit(cov_type="HC3")

    return results


# ---------------------------------------------------------------------------
# F3: Konfidenzintervalle und Beurteilung der Rekalibrierung
# ---------------------------------------------------------------------------

def compute_confidence_intervals(
    ols_results: sm.regression.linear_model.RegressionResultsWrapper,
    alpha: float = 0.05,
    welch_a: float = -1.25,
    welch_b: float = -1.0,
) -> Dict:
    """F3: 95%-KI (HC3) und Prüfung, ob Welchs Originalwerte (a=−1.25, b=−1) enthalten sind."""
    # Geschätzte Koeffizienten
    a_hat = ols_results.params[0]  # Intercept
    b_hat = ols_results.params[1]  # Steigung

    # HC3-robuste Standardfehler
    se_a = ols_results.bse[0]
    se_b = ols_results.bse[1]

    # Konfidenzintervalle (basierend auf HC3-robusten SE)
    ci = ols_results.conf_int(alpha=alpha)
    ci_a = (ci[0, 0], ci[0, 1])
    ci_b = (ci[1, 0], ci[1, 1])

    # Prüfung: Liegen Welchs Originalwerte innerhalb der KI?
    a_in_ci = ci_a[0] <= welch_a <= ci_a[1]
    b_in_ci = ci_b[0] <= welch_b <= ci_b[1]

    return {
        "a_hat": a_hat,
        "b_hat": b_hat,
        "se_a": se_a,
        "se_b": se_b,
        "ci_a": ci_a,
        "ci_b": ci_b,
        "R_squared": ols_results.rsquared,
        "R_squared_adj": ols_results.rsquared_adj,
        "n_obs": int(ols_results.nobs),
        # Signifikanzbeurteilung
        "welch_a_in_ci": a_in_ci,
        "welch_b_in_ci": b_in_ci,
        "signif_a": not a_in_ci,
        "signif_b": not b_in_ci,
    }


# ---------------------------------------------------------------------------
# Pipeline: Komplette Analyse für ein Instrument
# ---------------------------------------------------------------------------

def _extract_tail(z_all: np.ndarray, tail_quantile: float) -> np.ndarray:
    """Hilfsfunktion: Extrahiert den linken Tail bis zum Quantil (nur Z < 0)."""
    threshold = np.quantile(z_all, tail_quantile)
    z_tail = z_all[z_all <= threshold]
    z_tail = z_tail[z_tail < 0]
    return np.sort(z_tail)


def run_instrument_analysis(
    returns: np.ndarray,
    tail_quantile: float = 0.10,
    tail_quantile_secondary: float = 0.25,
    cdf_method: str = "weibull",
) -> Dict:
    """
    Komplette F1–F3-Pipeline für ein Instrument.

    Primäranalyse beim 10%-Quantil (methodisch näher an Welchs
    Extremtail-Fokus), Sekundäranalyse beim 25%-Quantil als
    Sensitivitätscheck. Regionsspezifische Fehlermetriken zeigen,
    wo jede Variante besser performt. Student-t df-Schätzung
    ermöglicht Einordnung in Welchs Table A1.

    Args:
        returns: Array von Renditen.
        tail_quantile: Primärquantil (Standard: 0.10).
        tail_quantile_secondary: Sekundärquantil (Standard: 0.25).
        cdf_method: Plotting-Position ('weibull' oder 'hazen').

    Returns:
        Dict mit Ergebnissen für Primär- und Sekundäranalyse,
        regionsspezifischen Metriken und Student-t-Validierung.
    """
    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    n_total = len(returns)

    # --- Schritt 1: Standardisierung ---
    z_all = standardize_returns(returns)

    # --- Schritt 2: Tail-Extraktion (Primär + Sekundär) ---
    z_tail = _extract_tail(z_all, tail_quantile)
    n_tail = len(z_tail)
    threshold = np.quantile(z_all, tail_quantile)

    if n_tail == 0:
        raise ValueError(
            f"Keine negativen Z-Werte im {tail_quantile:.0%}-Quantil gefunden. "
            "Tail-Quantil zu hoch gewählt oder Daten ungeeignet."
        )

    z_tail_sec = _extract_tail(z_all, tail_quantile_secondary)

    # --- Schritt 3: Deskriptive Statistik ---
    serial_dep = compute_serial_dependence(returns)
    descriptives = {
        "n_total": n_total,
        "n_tail": n_tail,
        "n_tail_secondary": len(z_tail_sec),
        "tail_quantile": tail_quantile,
        "tail_quantile_secondary": tail_quantile_secondary,
        "threshold_z": threshold,
        "threshold_z_secondary": np.quantile(z_all, tail_quantile_secondary),
        "mean": np.mean(returns),
        "std": np.std(returns, ddof=1),
        "skewness": float(pd.Series(returns).skew()),
        "excess_kurtosis": float(pd.Series(returns).kurtosis()),
        "min_return": np.min(returns),
        "max_return": np.max(returns),
        "ar1_sq": serial_dep["ar1_sq"],
        "lb_sq_pvalue": serial_dep["lb_sq_pvalue"],
    }

    # --- Schritt 4: F2 — OLS-Regression (Primär: 10%-Quantil) ---
    ols_results = run_ols_regression(z_tail, n_total, cdf_method=cdf_method)

    # --- Schritt 4b: OLS-Regression (Sekundär: 25%-Quantil) ---
    ols_results_sec = run_ols_regression(z_tail_sec, n_total, cdf_method=cdf_method)

    # --- Schritt 5: F3 — Konfidenzintervalle ---
    ci_results = compute_confidence_intervals(ols_results)
    ci_results_sec = compute_confidence_intervals(ols_results_sec)

    # --- Schritt 6: F1 — Tail-Vergleich (auf Primär-Tail evaluiert) ---
    tail_comparison = compute_tail_comparison(
        z_tail, n_total,
        a_recal=ci_results["a_hat"],
        b_recal=ci_results["b_hat"],
    )

    # Globale Gütemasse
    p_emp = tail_comparison["P_empirisch"].values
    error_normal = compute_error_metrics(tail_comparison["P_normal"].values, p_emp)
    error_welch_orig = compute_error_metrics(tail_comparison["P_welch_orig"].values, p_emp)
    error_welch_recal = compute_error_metrics(tail_comparison["P_welch_recal"].values, p_emp)

    # --- Schritt 7: Regionsspezifische Fehlermetriken ---
    regional_errors = compute_regional_error_metrics(
        tail_comparison, z_thresholds=[-2, -3]
    )

    # --- Schritt 8: Student-t-Validierung ---
    t_fit = estimate_student_t_df(returns)
    t_coeffs = student_t_welch_coefficients(t_fit["df"])
    student_t_validation = {
        "df": t_fit["df"],
        "loc": t_fit["loc"],
        "scale": t_fit["scale"],
        "theoretical_a": t_coeffs["a"],
        "theoretical_b": t_coeffs["b"],
        "theoretical_R2": t_coeffs["R2"],
    }

    return {
        "descriptives": descriptives,
        "ols_results": ols_results,
        "ci_results": ci_results,
        "ols_results_secondary": ols_results_sec,
        "ci_results_secondary": ci_results_sec,
        "tail_comparison": tail_comparison,
        "errors": {
            "normal": error_normal,
            "welch_orig": error_welch_orig,
            "welch_recal": error_welch_recal,
        },
        "regional_errors": regional_errors,
        "student_t_validation": student_t_validation,
    }
