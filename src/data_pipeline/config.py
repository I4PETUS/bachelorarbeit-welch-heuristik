"""
Konfigurationsdatei für die Datenaufbereitung und Analyse.

Enthält zentrale Konstanten, Pfade und Einstellungen, die im gesamten Projekt
verwendet werden.
"""

import os
from pathlib import Path
from datetime import datetime

# Projektpfade (config.py liegt unter <root>/src/data_pipeline/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_DIR = DATA_DIR / "raw"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Sicherstellen, dass Verzeichnisse existieren
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# LSEG/Refinitiv Konfiguration
DEFAULT_FIELDS = ["TRDPRC_1"]  # Schlusskurs

# Stichtag der Stichprobenziehung für die Bachelorarbeit.
# Fixiert für Reproduzierbarkeit: gezogen am 2026-04-03 mit Cutoff 2026-04-02,
# damit alle vollen Kalenderjahre 2000–2025 sowie das erste Quartal 2026
# vollständig in die Analyse einfliessen. Override via Umgebungsvariablen
# DATA_START_DATE / DATA_END_DATE (siehe run_acquisition.py).
SAMPLE_START_DATE = "2000-01-01"
SAMPLE_END_DATE = "2026-04-02"

# Rückwärtskompatibilität (von lseg_data.py importiert)
DEFAULT_START_DATE = SAMPLE_START_DATE
DEFAULT_END_DATE = SAMPLE_END_DATE

# Bekannte Instrumente
INSTRUMENTS = {
    "SMI": ".SSMI",
    "SPI": ".SSPI",
    # Weitere Instrumente können hier hinzugefügt werden
}

# Stichproben-Instrumente für Bachelorarbeit (Total Return)
SAMPLE_INSTRUMENTS = {
    "SPI_TR": ".SSHI",            # Swiss Performance Index Total Return
    "Roche": "ROPC.S",            # Roche Holding AG (Total Return)
    "UBS": "UBSG.S",              # UBS Group AG
    "Nestle": "NESN.S"            # Nestlé SA
}

# Felder für Total Return-Daten (TR.PriceClose statt TRDPRC_1)
TR_FIELDS = ["TR.PriceClose.date", "TR.PriceClose"]

# Analyse-Parameter
# Handelstage pro Jahr - Marktspezifische Werte
TRADING_DAYS_PER_YEAR = {
    "default": 252,      # Akademischer Standard / USA
    "CH": 252,           # Schweiz (SIX Swiss Exchange)
    "US": 252,           # USA (NYSE, NASDAQ)
    "DE": 255,           # Deutschland (XETRA)
    "UK": 252,           # UK (LSE)
    "EU": 252,           # Europa (STOXX)
}

# Für Rückwärtskompatibilität: Default-Wert als Integer
TRADING_DAYS_PER_YEAR_DEFAULT = TRADING_DAYS_PER_YEAR["default"]

RISK_FREE_RATE = 0.0  # Kann angepasst werden (z.B. SARON für CHF)

# Pandas Display-Optionen
PANDAS_DISPLAY_OPTIONS = {
    "display.max_columns": None,
    "display.precision": 6,
    "display.float_format": "{:.6f}".format,
}

# Plot-Standardeinstellungen
PLOT_STYLE = {
    "figure.figsize": (14, 7),
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
}

# Farben für Plots
PLOT_COLORS = {
    "primary": "steelblue",
    "secondary": "coral",
    "positive": "green",
    "negative": "red",
    "neutral": "gray",
}

# Export-Einstellungen
EXPORT_DATE_FORMAT = "%Y-%m-%d"
CSV_ENCODING = "utf-8"
CSV_SEPARATOR = ","


def get_output_filename(base_name: str, extension: str = "csv") -> Path:
    """
    Generiert einen Dateinamen mit aktuellem Datum.
    
    Args:
        base_name: Basis-Dateiname (z.B. 'returns_analysis')
        extension: Dateierweiterung ohne Punkt (Standard: 'csv')
    
    Returns:
        Path-Objekt mit vollständigem Pfad
    """
    today = datetime.now().strftime(EXPORT_DATE_FORMAT)
    filename = f"{base_name}_{today}.{extension}"
    return PROCESSED_DATA_DIR / filename


def apply_pandas_options():
    """Wendet die Standard-Pandas-Anzeigeoptionen an."""
    import pandas as pd
    for option, value in PANDAS_DISPLAY_OPTIONS.items():
        pd.set_option(option, value)


def calculate_empirical_trading_days(df, date_column: str = "Date") -> float:
    """
    Berechnet die durchschnittliche Anzahl Handelstage pro Jahr empirisch aus den Daten.
    
    Dies ist die methodisch korrekteste Vorgehensweise, da sie die tatsächlichen
    Handelstage des spezifischen Marktes und Zeitraums berücksichtigt.
    
    Args:
        df: DataFrame mit Datumsspalte
        date_column: Name der Datumsspalte
    
    Returns:
        Durchschnittliche Anzahl Handelstage pro Jahr (float)
    
    Beispiel:
        >>> trading_days = calculate_empirical_trading_days(df)
        >>> print(f"Empirische Handelstage: {trading_days:.1f}")
    """
    import pandas as pd
    
    df = df.copy()
    df[date_column] = pd.to_datetime(df[date_column])
    
    # Handelstage pro Jahr zählen
    trading_days_per_year = df.groupby(df[date_column].dt.year)[date_column].count()
    
    # Durchschnitt berechnen (ohne unvollständige Jahre wenn möglich)
    years = trading_days_per_year.index
    if len(years) > 2:
        # Erstes und letztes Jahr ausschließen (oft unvollständig)
        avg_trading_days = trading_days_per_year.iloc[1:-1].mean()
    else:
        avg_trading_days = trading_days_per_year.mean()
    
    return avg_trading_days
