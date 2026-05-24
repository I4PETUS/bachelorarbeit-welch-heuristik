"""Welch-Heuristik: Empirische Tail-Analyse für die Bachelorarbeit.

Module:
    core                — Welch-Transformation, empirische CDF, Z'-Berechnung
    analysis            — Hauptanalyse F1–F3 (Tail-Vergleich, OLS, Konfidenzintervalle)
    inference_advanced  — Block-Bootstrap-Konfidenzintervalle
    robustness          — Subsample, Schwellenwert- und Plotting-Position-Sensitivität
    figures             — Thesis-Visualisierungen
    run_analysis        — Entry Point (`python -m welch`)
"""

__version__ = "1.0.0"
