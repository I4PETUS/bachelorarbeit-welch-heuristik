"""Robustheitschecks: Subsample-Analyse, Schwellenwert-Sensitivität, Plotting-Position (vgl. Thesis §3.5)."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from .core import (
    welch_tail_prob,
    normal_tail_prob,
    standardize_returns,
    empirical_cdf,
)
from .analysis import (
    run_ols_regression,
    compute_confidence_intervals,
    compute_error_metrics,
)


# Schweizer Daumenregel-Form: rekalibrierter Intercept (-1.2) mit Welchs
# Original-Steigung (-1.0).
DAUMENREGEL_COEFFS: Tuple[float, float] = (-1.2, -1.0)


# ---------------------------------------------------------------------------
# 1. Subsample-Analyse (Out-of-Sample-Evaluation)
# ---------------------------------------------------------------------------

def subsample_analysis(
    df: pd.DataFrame,
    return_column: str = "Log_Return",
    date_column: str = "Date",
    split_date: str = "2015-12-31",
    tail_quantile: float = 0.10,
    cdf_method: str = "weibull",
    fixed_variants: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict:
    """OOS-Evaluation: Train auf Teilzeitraum 1, Test auf Teilzeitraum 2, RMSE-Vergleich.

    Args:
        fixed_variants: Optional. Zusätzliche feste $(a, b)$-Varianten, deren
            OOS-Fehler analog zu ``welch_orig`` berechnet werden. Default:
            ``{"welch_daumenregel": DAUMENREGEL_COEFFS}`` (Schweizer Daumenregel-Form
            $\\hat{a} = -1.2$, $b = -1$; vgl. Thesis §5.5).
    """
    if fixed_variants is None:
        fixed_variants = {"welch_daumenregel": DAUMENREGEL_COEFFS}

    df = df.copy()
    df[date_column] = pd.to_datetime(df[date_column])
    split = pd.Timestamp(split_date)

    # --- Teilzeitraum 1: Training ---
    df_train = df[df[date_column] <= split]
    returns_train = df_train[return_column].dropna().values
    z_train = standardize_returns(returns_train)
    n_train = len(z_train)
    threshold_train = np.quantile(z_train, tail_quantile)
    z_tail_train = z_train[z_train <= threshold_train]
    z_tail_train = z_tail_train[z_tail_train < 0]
    z_tail_train = np.sort(z_tail_train)

    # OLS auf Teilzeitraum 1
    ols_train = run_ols_regression(z_tail_train, n_train, cdf_method=cdf_method)
    ci_train = compute_confidence_intervals(ols_train)

    # --- Teilzeitraum 2: Test (Out-of-Sample) ---
    df_test = df[df[date_column] > split]
    returns_test = df_test[return_column].dropna().values
    z_test = standardize_returns(returns_test)
    n_test = len(z_test)
    threshold_test = np.quantile(z_test, tail_quantile)
    z_tail_test = z_test[z_test <= threshold_test]
    z_tail_test = z_tail_test[z_tail_test < 0]
    z_tail_test = np.sort(z_tail_test)
    n_tail_test = len(z_tail_test)

    # Empirische Wahrscheinlichkeiten im Testzeitraum
    ranks_test = np.arange(1, n_tail_test + 1)
    p_empirical_test = empirical_cdf(ranks_test, n_test, method=cdf_method)

    # Prognostizierte Wahrscheinlichkeiten (Out-of-Sample)
    p_normal = normal_tail_prob(z_tail_test)
    p_welch_orig = welch_tail_prob(z_tail_test, a=-1.25, b=-1.0)
    p_welch_recal = welch_tail_prob(z_tail_test, a=ci_train["a_hat"], b=ci_train["b_hat"])

    # RMSE-Vergleich im Testzeitraum
    errors_oos = {
        "normal": compute_error_metrics(p_normal, p_empirical_test),
        "welch_orig": compute_error_metrics(p_welch_orig, p_empirical_test),
        "welch_recal": compute_error_metrics(p_welch_recal, p_empirical_test),
    }

    # Zusätzliche Varianten mit fixen $(a, b)$-Koeffizienten (z. B. Daumenregel-Form).
    # Diese werden — wie ``welch_orig`` — als ex-ante festgelegte Designentscheidung
    # behandelt. Die Schweizer Daumenregel ($\hat{a}=-1.2$, $b=-1$) wird in der
    # Thesis explizit aus dem Trainings-Schätzer 2000–2015 (SPI TR:
    # $\hat{a}_{\text{train}}=-1.186 \approx -1.2$) abgeleitet, womit die
    # OOS-Auswertung frei von Look-Ahead-Information aus dem Testzeitraum ist.
    for variant_name, (a, b) in fixed_variants.items():
        p_variant = welch_tail_prob(z_tail_test, a=a, b=b)
        errors_oos[variant_name] = compute_error_metrics(p_variant, p_empirical_test)

    # --- Full-Sample zum Vergleich ---
    returns_full = df[return_column].dropna().values
    z_full = standardize_returns(returns_full)
    n_full = len(z_full)
    threshold_full = np.quantile(z_full, tail_quantile)
    z_tail_full = z_full[z_full <= threshold_full]
    # Filter: Nur negative Z-Werte (linker Tail / Verlustseite)
    z_tail_full = z_tail_full[z_tail_full < 0]
    z_tail_full = np.sort(z_tail_full)
    ols_full = run_ols_regression(z_tail_full, n_full, cdf_method=cdf_method)
    ci_full = compute_confidence_intervals(ols_full)

    return {
        "train_period": (str(df_train[date_column].min().date()),
                         str(df_train[date_column].max().date())),
        "test_period": (str(df_test[date_column].min().date()),
                        str(df_test[date_column].max().date())),
        "n_train": n_train,
        "n_test": n_test,
        "n_tail_train": len(z_tail_train),
        "n_tail_test": n_tail_test,
        "coefficients_train": {"a_hat": ci_train["a_hat"], "b_hat": ci_train["b_hat"],
                               "R2": ci_train["R_squared"]},
        "coefficients_full": {"a_hat": ci_full["a_hat"], "b_hat": ci_full["b_hat"],
                              "R2": ci_full["R_squared"]},
        "fixed_variants": dict(fixed_variants),
        "errors_oos": errors_oos,
    }


# ---------------------------------------------------------------------------
# 2. Sensitivität der Tail-Schwelle
# ---------------------------------------------------------------------------

def threshold_sensitivity(
    returns: np.ndarray,
    quantiles: List[float] = [0.05, 0.10, 0.15, 0.25],
    cdf_method: str = "weibull",
) -> pd.DataFrame:
    """Regression bei verschiedenen Quantilgrenzen — prüft Stabilität von â, b̂, R²."""
    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    z_all = standardize_returns(returns)
    n_total = len(z_all)

    rows = []
    for q in quantiles:
        threshold = np.quantile(z_all, q)
        z_tail = z_all[z_all <= threshold]
        
        # Filter: Nur negative Z-Werte (linker Tail / Verlustseite)
        z_tail = z_tail[z_tail < 0]
        z_tail = np.sort(z_tail)
        
        if len(z_tail) == 0:
            continue  # Überspringe Quantile ohne negative Z-Werte

        ols_res = run_ols_regression(z_tail, n_total, cdf_method=cdf_method)
        ci_res = compute_confidence_intervals(ols_res)

        rows.append({
            "Quantil": f"{q:.0%}",
            "n_tail": ci_res["n_obs"],
            "a_hat": ci_res["a_hat"],
            "se_a": ci_res["se_a"],
            "b_hat": ci_res["b_hat"],
            "se_b": ci_res["se_b"],
            "R2": ci_res["R_squared"],
            "a_in_CI": ci_res["welch_a_in_ci"],
            "b_in_CI": ci_res["welch_b_in_ci"],
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Plotting-Position-Sensitivität
# ---------------------------------------------------------------------------

def plotting_position_sensitivity(
    returns: np.ndarray,
    tail_quantile: float = 0.10,
) -> pd.DataFrame:
    """Vergleicht Weibull- vs. Hazen-Rangformel — Embrechts et al. (1997) vs. Hazen."""
    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    z_all = standardize_returns(returns)
    n_total = len(z_all)
    threshold = np.quantile(z_all, tail_quantile)
    z_tail = z_all[z_all <= threshold]
    
    # Filter: Nur negative Z-Werte (linker Tail / Verlustseite)
    z_tail = z_tail[z_tail < 0]
    z_tail = np.sort(z_tail)

    rows = []
    for method in ["weibull", "hazen"]:
        ols_res = run_ols_regression(z_tail, n_total, cdf_method=method)
        ci_res = compute_confidence_intervals(ols_res)

        rows.append({
            "Methode": method.capitalize(),
            "Referenz": ("Embrechts et al. (1997)" if method == "weibull"
                         else "Hazen-Formel"),
            "a_hat": ci_res["a_hat"],
            "se_a": ci_res["se_a"],
            "b_hat": ci_res["b_hat"],
            "se_b": ci_res["se_b"],
            "R2": ci_res["R_squared"],
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Zusammenfassung aller Robustheitschecks
# ---------------------------------------------------------------------------

def robustness_summary(
    df: pd.DataFrame,
    returns: np.ndarray,
    return_column: str = "Log_Return",
    date_column: str = "Date",
    split_date: str = "2015-12-31",
    tail_quantile: float = 0.10,
    quantiles: List[float] = [0.05, 0.10, 0.15, 0.25],
    cdf_method: str = "weibull",
    fixed_variants: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict:
    """Führt alle drei Robustheitschecks durch und fasst sie zusammen."""
    return {
        "subsample": subsample_analysis(
            df, return_column=return_column, date_column=date_column,
            split_date=split_date, tail_quantile=tail_quantile,
            cdf_method=cdf_method, fixed_variants=fixed_variants,
        ),
        "threshold_sensitivity": threshold_sensitivity(
            returns, quantiles=quantiles, cdf_method=cdf_method,
        ),
        "plotting_position": plotting_position_sensitivity(
            returns, tail_quantile=tail_quantile,
        ),
    }
