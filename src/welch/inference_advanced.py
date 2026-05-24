"""Inferenzverfahren: Block-Bootstrap-Konfidenzintervalle."""

import numpy as np
import statsmodels.api as sm
from typing import Dict, Optional

from .core import compute_z_prime_empirical, standardize_returns



# ---------------------------------------------------------------------------
# Block-Bootstrap (stationärer Bootstrap)
# ---------------------------------------------------------------------------

def block_bootstrap_ci(
    returns: np.ndarray,
    tail_quantile: float = 0.1,
    B: int = 10_000,
    alpha: float = 0.05,
    mean_block_length: Optional[int] = None,
    cdf_method: str = "weibull",
    random_state: Optional[int] = 42,
) -> Dict:
    """Stationärer Block-Bootstrap-KI für (â, b̂) — Politis & Romano (1994)."""
    rng = np.random.default_rng(random_state)
    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    n = len(returns)

    # Mittlere Blocklänge: Heuristik N^(1/3), Politis & Romano (1994)
    if mean_block_length is None:
        mean_block_length = max(1, int(np.round(n ** (1 / 3))))

    # Geometrische Verteilung für Blocklängen (stationärer Bootstrap)
    # P(Blocklänge = k) = p * (1-p)^(k-1), wobei p = 1/L
    p_geom = 1.0 / mean_block_length

    a_boot = np.empty(B)
    b_boot = np.empty(B)

    for i in range(B):
        # Stationärer Block-Bootstrap: Pseudo-Zeitreihe erzeugen
        boot_returns = _stationary_bootstrap_sample(returns, p_geom, n, rng)

        # Gesamte Pipeline: Standardisierung → Tail → Regression
        # WICHTIG: Threshold wird für jede Bootstrap-Replikation neu geschätzt
        # → Bootstrap der kompletten Prozedur (inkl. Tail-Selektion)
        z_all = standardize_returns(boot_returns)
        threshold = np.quantile(z_all, tail_quantile)
        z_tail = z_all[z_all <= threshold]
        
        # Filter: Nur negative Z-Werte (linker Tail / Verlustseite)
        z_tail = z_tail[z_tail < 0]
        z_tail = np.sort(z_tail)

        if len(z_tail) < 10:
            a_boot[i] = np.nan
            b_boot[i] = np.nan
            continue

        z_prime_emp = compute_z_prime_empirical(z_tail, len(boot_returns), method=cdf_method)
        log_neg_z = np.log(-z_tail)
        X = sm.add_constant(log_neg_z)

        try:
            res = sm.OLS(z_prime_emp, X).fit(cov_type="HC3", disp=0)
            a_boot[i] = res.params[0]
            b_boot[i] = res.params[1]
        except Exception:
            a_boot[i] = np.nan
            b_boot[i] = np.nan

    # Fehlgeschlagene Replikationen entfernen
    valid = ~(np.isnan(a_boot) | np.isnan(b_boot))
    a_boot = a_boot[valid]
    b_boot = b_boot[valid]
    B_valid = len(a_boot)

    # Perzentil-KI — Politis & Romano (1994)
    lower = alpha / 2
    upper = 1 - alpha / 2
    ci_a = (float(np.quantile(a_boot, lower)), float(np.quantile(a_boot, upper)))
    ci_b = (float(np.quantile(b_boot, lower)), float(np.quantile(b_boot, upper)))

    return {
        "B_total": B,
        "B_valid": B_valid,
        "mean_block_length": mean_block_length,
        "a_boot_mean": float(np.mean(a_boot)),
        "b_boot_mean": float(np.mean(b_boot)),
        "a_boot_se": float(np.std(a_boot, ddof=1)),
        "b_boot_se": float(np.std(b_boot, ddof=1)),
        "ci_a_percentile": ci_a,
        "ci_b_percentile": ci_b,
        "welch_a_in_ci": ci_a[0] <= -1.25 <= ci_a[1],
        "welch_b_in_ci": ci_b[0] <= -1.0 <= ci_b[1],
        # Rohdaten der Bootstrap-Replikate für Dichteplots (figures.py)
        "a_boot_samples": a_boot,
        "b_boot_samples": b_boot,
    }


def _stationary_bootstrap_sample(
    data: np.ndarray,
    p_geom: float,
    target_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pseudo-Zeitreihe via stationären Bootstrap mit geometrischen Blocklängen."""
    n = len(data)
    result = np.empty(target_length)
    pos = 0

    while pos < target_length:
        # Zufälliger Startpunkt (uniform)
        start = rng.integers(0, n)
        # Geometrisch verteilte Blocklänge
        block_len = rng.geometric(p_geom)
        block_len = min(block_len, target_length - pos)

        for j in range(block_len):
            # Zirkuläres Wrapping: Index mod N
            result[pos] = data[(start + j) % n]
            pos += 1
            if pos >= target_length:
                break

    return result


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_advanced_inference(
    returns: np.ndarray,
    tail_quantile: float = 0.1,
    B: int = 10_000,
    cdf_method: str = "weibull",
    random_state: Optional[int] = 42,
) -> Dict:
    """Führt Block-Bootstrap-KI für (â, b̂) für ein Instrument durch."""
    return {
        "bootstrap_block": block_bootstrap_ci(
            returns, tail_quantile=tail_quantile, B=B,
            cdf_method=cdf_method, random_state=random_state,
        ),
    }
