"""Kernfunktionen für Welchs Heuristik (Transformation, emp. CDF, Z'-Berechnung)."""

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Welch-Transformation
# ---------------------------------------------------------------------------

def welch_transform(z: np.ndarray, a: float = -1.25, b: float = -1.0) -> np.ndarray:
    """
    Transformiert Z-Scores gemäss Welchs Heuristik.

    Formel: Z' = a + b * log(-Z)  für Z < 0
    Originalwerte: a = -1.25, b = -1  (Welch, 2024, Eq. 1)

    Die logarithmische Kompression bewirkt, dass extreme negative Z-Scores
    (z.B. -6σ) einen weniger extremen Z'-Wert erhalten, was die unter der
    Normalverteilung zu niedrigen Tail-Wahrscheinlichkeiten nach oben
    korrigiert.

    Args:
        z: Array von Z-Scores (müssen < 0 sein)
        a: Intercept der Transformation (Standard: -1.25)
        b: Steigung der Transformation (Standard: -1.0)

    Returns:
        Transformierte Z'-Werte
    """
    z = np.asarray(z, dtype=float)
    if np.any(z >= 0):
        raise ValueError("Welch-Transformation nur für Z < 0 definiert (linker Tail).")
    # Welch (2024), Gleichung 1: Z' = a + b * ln(-Z)
    return a + b * np.log(-z)


def welch_tail_prob(z: np.ndarray, a: float = -1.25, b: float = -1.0) -> np.ndarray:
    """Korrigierte Tail-Wahrscheinlichkeit Φ(Z') — Welch (2024)."""
    z_prime = welch_transform(z, a, b)
    return stats.norm.cdf(z_prime)


def normal_tail_prob(z: np.ndarray) -> np.ndarray:
    """Benchmark-Tail-Wahrscheinlichkeit Φ(Z) unter Normalverteilungsannahme."""
    return stats.norm.cdf(np.asarray(z, dtype=float))


# ---------------------------------------------------------------------------
# Empirische Verteilungsfunktion (Plotting Positions)
# ---------------------------------------------------------------------------

def empirical_cdf(
    ranks: np.ndarray,
    n: int,
    method: str = "weibull"
) -> np.ndarray:
    """Empirische CDF via Weibull i/(N+1) oder Hazen (i−0.5)/N — Embrechts et al. (1997), S. 187."""
    ranks = np.asarray(ranks, dtype=float)
    if method == "weibull":
        # Weibull-Formel nach Embrechts et al. (1997), S. 187
        # Vorteil: vermeidet Randwerte 0 und 1, numerisch stabil für Φ⁻¹
        return ranks / (n + 1)
    elif method == "hazen":
        # Hazen-Formel: (i - 0.5) / N
        # Alternative Plotting-Position, verwendet als Robustheitscheck
        return (ranks - 0.5) / n
    else:
        raise ValueError(f"Unbekannte Methode '{method}'. Erlaubt: 'weibull', 'hazen'.")


def compute_z_prime_empirical(
    z_sorted: np.ndarray,
    n_total: int,
    method: str = "weibull"
) -> np.ndarray:
    """Ẑ'_i = Φ⁻¹(F̂(Z_i)) — empirische Z'-Werte aus Rangformel und Inversion."""
    z_sorted = np.asarray(z_sorted, dtype=float)
    n_tail = len(z_sorted)
    # Ränge 1, 2, ..., n_tail (relativ zur Gesamtstichprobe)
    ranks = np.arange(1, n_tail + 1)
    # Empirische CDF: F̂(Z_i) = rank_i / (N + 1) bzw. Hazen-Variante
    ecdf_values = empirical_cdf(ranks, n_total, method=method)
    # Φ⁻¹(F̂(Z_i)) — Inversion der Standard-Normalverteilung
    # scipy.stats.norm.ppf ist die Quantilfunktion (inverse CDF)
    return stats.norm.ppf(ecdf_values)


# ---------------------------------------------------------------------------
# Rendite-Standardisierung
# ---------------------------------------------------------------------------

def standardize_returns(returns: np.ndarray) -> np.ndarray:
    """Z = (r − μ̂) / σ̂ — Standardisierung mit ddof=1, konsistent mit Welch (2024)."""
    returns = np.asarray(returns, dtype=float)
    mu = np.mean(returns)
    # ddof=1: Stichproben-Standardabweichung (Bessel-Korrektur)
    sigma = np.std(returns, ddof=1)
    return (returns - mu) / sigma


# ---------------------------------------------------------------------------
# Student-t-Schätzung und Welch-Koeffizienten (Table A1)
# ---------------------------------------------------------------------------

def estimate_student_t_df(returns: np.ndarray) -> dict:
    """
    Schätzt die Freiheitsgrade einer Student-t-Verteilung per MLE.

    Dient der Einordnung in Welchs Table A1: Für welchen df-Wert
    liefert die Student-t-Verteilung die beste Approximation der
    empirischen Renditeverteilung?

    Args:
        returns: Array von (nicht-standardisierten) Renditen.

    Returns:
        Dict mit df, loc, scale und dem Ergebnis der MLE-Schätzung.
    """
    returns = np.asarray(returns, dtype=float)
    # MLE-Schätzung: df, loc, scale
    df_hat, loc_hat, scale_hat = stats.t.fit(returns)
    return {
        "df": df_hat,
        "loc": loc_hat,
        "scale": scale_hat,
    }


def student_t_welch_coefficients(
    df: float,
    z_min: float = -10.0,
    z_max: float = -1.5,
    n_points: int = 5000,
) -> dict:
    """
    Leitet theoretische (a, b) aus Z' = Φ⁻¹(F_t(Z; df)) via OLS ab.

    Reproduziert Welchs Table A1: Für eine Student-t-Verteilung mit
    gegebenem df werden die besten log-linearen Koeffizienten berechnet,
    die Z' = a + b·log(−Z) im Bereich [z_min, z_max] approximieren.

    Die t-Verteilung wird auf Varianz 1 skaliert (scale =
    √((df−2)/df)). Sonst ergäbe sich ein Skalenmismatch gegenüber den
    empirischen Z-Scores, die per standardize_returns auf Var=1 normiert
    werden, mit systematischem Bias auf den Intercept a (≈ +0.5 für
    df ≈ 3) und einem kleineren Restbias auf die Steigung b.

    Args:
        df: Freiheitsgrade der Student-t-Verteilung (df > 2 erforderlich,
            damit die Varianz endlich ist).
        z_min: Untere Grenze des Fit-Bereichs (Standard: -10).
        z_max: Obere Grenze des Fit-Bereichs (Standard: -1.5).
        n_points: Anzahl Stützstellen für den Fit.

    Returns:
        Dict mit a, b, R² des Fits.
    """
    if df <= 2:
        raise ValueError(
            f"student_t_welch_coefficients: df={df} ≤ 2 hat unendliche Varianz, "
            "Skalierung auf Var=1 nicht definiert."
        )
    # Skalierung auf Var=1: t mit df hat Var=df/(df-2); scale=√((df-2)/df)
    # Konsistenz mit standardisierten empirischen Z-Scores (Var=1).
    scale = np.sqrt((df - 2) / df)
    z_grid = np.linspace(z_min, z_max, n_points)
    # Tail-Wahrscheinlichkeit unter auf Var=1 skalierter Student-t
    p_t = stats.t.cdf(z_grid, df=df, scale=scale)
    # Äquivalenter Normal-Z-Score
    z_prime = stats.norm.ppf(p_t)
    # Regressor: log(-Z)
    log_neg_z = np.log(-z_grid)
    # OLS: Z' = a + b·log(-Z)
    X = np.column_stack([np.ones_like(log_neg_z), log_neg_z])
    beta, residuals, _, _ = np.linalg.lstsq(X, z_prime, rcond=None)
    a_fit, b_fit = beta[0], beta[1]
    z_prime_hat = X @ beta
    ss_res = np.sum((z_prime - z_prime_hat) ** 2)
    ss_tot = np.sum((z_prime - z_prime.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    return {"a": a_fit, "b": b_fit, "R2": r2}
