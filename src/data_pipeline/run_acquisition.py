"""Entry Point: Orchestriert die Datenakquisition für die Welch-Heuristik-Analyse.

Lädt historische Total-Return-Preisdaten aller Stichprobeninstrumente via LSEG
Workspace (Refinitiv), bereinigt diese, validiert die Datenqualität und
berechnet logarithmische Tagesrenditen.

Erzeugt drei zeitgestempelte Dateien unter `data/processed/`:

    sample_instruments_prices_<YYYY-MM-DD>.csv
    sample_instruments_returns_<YYYY-MM-DD>.csv
    sample_instruments_metadata_<YYYY-MM-DD>.json

Aufruf vom Repo-Root (nach `pip install -e .`):

    python -m data_pipeline

Voraussetzungen:
    - LSEG Workspace Desktop-Anwendung läuft
    - `RD_APP_KEY` ist in `.env` gesetzt (siehe `.env.example`)

Standardmässig wird der in der Bachelorarbeit dokumentierte Stichtag verwendet
(`SAMPLE_START_DATE` = 2000-01-01, `SAMPLE_END_DATE` = 2026-04-02), damit
Wiederholungsläufe deterministisch denselben Zeitraum abfragen.

Optional via Umgebungsvariablen überschreibbar:
    DATA_START_DATE  — Startdatum (Standard: SAMPLE_START_DATE aus config)
    DATA_END_DATE    — Enddatum   (Standard: SAMPLE_END_DATE aus config)
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from .config import (
    PROCESSED_DATA_DIR,
    SAMPLE_END_DATE,
    SAMPLE_INSTRUMENTS,
    SAMPLE_START_DATE,
    TR_FIELDS,
    apply_pandas_options,
)
from .io_utils import save_dataframe, save_metadata
from .lseg_data import LSEGDataFetcher
from .preprocessing import clean_data, print_validation_report, validate_data


# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------

# Validierungs-Parameter (vgl. notebooks/01_data_acquisition.ipynb)
MIN_OBSERVATIONS = 100
OUTLIER_STD_THRESHOLD = 10.0

# Standard-Dateinamen für die drei Outputs
PRICES_BASENAME = "sample_instruments_prices"
RETURNS_BASENAME = "sample_instruments_returns"
METADATA_BASENAME = "sample_instruments_metadata"


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def _resolve_dates() -> tuple[str, str]:
    """Gibt (start_date, end_date) zurück; honoriert Umgebungsvariablen.

    Standardmässig werden der in `config.SAMPLE_START_DATE` /
    `config.SAMPLE_END_DATE` festgelegte, in der Bachelorarbeit dokumentierte
    Stichtag verwendet.
    """
    start_date = os.environ.get("DATA_START_DATE", SAMPLE_START_DATE)
    end_date = os.environ.get("DATA_END_DATE", SAMPLE_END_DATE)
    return start_date, end_date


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
    """Führt die gesamte Datenakquisition durch und speichert alle Ergebnisse."""
    apply_pandas_options()

    _print_header("Datenakquisition — Bachelorarbeit Welch-Heuristik")

    start_date, end_date = _resolve_dates()
    rics = list(SAMPLE_INSTRUMENTS.values())

    print(f"\nStichprobeninstrumente: {list(SAMPLE_INSTRUMENTS.keys())}")
    print(f"RICs:                   {rics}")
    print(f"Felder:                 {TR_FIELDS}")
    print(f"Zeitraum:               {start_date} bis {end_date}")

    # --- 1) Download via LSEG Workspace -----------------------------------
    _print_section("1) LSEG Workspace Download")
    with LSEGDataFetcher() as fetcher:
        df_raw = fetcher.fetch_historical_data(
            rics=rics,
            fields=TR_FIELDS,
            start_date=start_date,
            end_date=end_date,
        )
    print(f"\nRohdaten geladen: {df_raw.shape}")

    # --- 2) Bereinigung ----------------------------------------------------
    _print_section("2) Datenbereinigung")
    df_clean = clean_data(
        df_raw,
        date_column="Date",
        price_column="Close",
        instrument_column="Instrument",
        drop_na=True,
        remove_duplicates=True,
        sort_data=True,
        verbose=True,
    )

    # --- 3) Validierung ----------------------------------------------------
    _print_section("3) Datenvalidierung")
    validation_results = validate_data(
        df_clean,
        date_column="Date",
        price_column="Close",
        instrument_column="Instrument",
        min_observations=MIN_OBSERVATIONS,
        check_negative_prices=True,
        check_zero_prices=True,
        check_outliers=True,
        outlier_std_threshold=OUTLIER_STD_THRESHOLD,
    )
    print_validation_report(validation_results)

    # --- 4) Logarithmische Tagesrenditen ----------------------------------
    _print_section("4) Logarithmische Tagesrenditen")

    # Lesbare Instrument-Namen ergänzen (RIC -> Anzeigename)
    instrument_mapping = {ric: name for name, ric in SAMPLE_INSTRUMENTS.items()}
    df_clean["Instrument_Name"] = df_clean["Instrument"].map(instrument_mapping)

    # Sortierung sicherstellen, dann Returns pro Instrument berechnen
    df_clean = df_clean.sort_values(["Instrument", "Date"]).reset_index(drop=True)
    df_clean["Log_Return"] = df_clean.groupby("Instrument")["Close"].transform(
        lambda x: np.log(x / x.shift(1))
    )
    df_clean["Simple_Return"] = df_clean.groupby("Instrument")["Close"].transform(
        lambda x: x.pct_change()
    )

    df_returns = df_clean.dropna(subset=["Log_Return"]).copy()
    n_missing = int(df_clean["Log_Return"].isna().sum())
    print(f"   Beobachtungen mit Renditen: {len(df_returns):,}")
    print(f"   Fehlende Werte (erste Beobachtung pro Instrument): {n_missing}")

    # Kurze deskriptive Übersicht
    stats_summary = (
        df_returns.groupby("Instrument_Name")["Log_Return"]
        .agg(
            count="count",
            mean="mean",
            std="std",
            min="min",
            max="max",
            skew=lambda x: x.skew(),
            kurtosis=lambda x: x.kurtosis(),
        )
        .round(6)
    )
    print("\n   Deskriptive Statistik der log. Tagesrenditen:")
    print(stats_summary.to_string())

    # --- 5) Datenexport ----------------------------------------------------
    _print_section("5) Datenexport")
    output_path_prices = save_dataframe(
        df_clean,
        filename=PRICES_BASENAME,
        directory=PROCESSED_DATA_DIR,
        add_timestamp=True,
        file_format="csv",
        index=False,
    )
    output_path_returns = save_dataframe(
        df_returns,
        filename=RETURNS_BASENAME,
        directory=PROCESSED_DATA_DIR,
        add_timestamp=True,
        file_format="csv",
        index=False,
    )

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "data_source": "LSEG Workspace (Refinitiv)",
        "instruments": SAMPLE_INSTRUMENTS,
        "fields": TR_FIELDS,
        "start_date": start_date,
        "end_date": df_clean["Date"].max().isoformat(),
        "total_observations": int(len(df_clean)),
        "observations_with_returns": int(len(df_returns)),
        "return_type": "logarithmic",
        "validation_results": {
            "warnings_count": len(validation_results["warnings"]),
            "errors_count": len(validation_results["errors"]),
        },
        "files": {
            "prices": output_path_prices.name,
            "returns": output_path_returns.name,
        },
    }
    metadata_path = save_metadata(
        metadata,
        filename=METADATA_BASENAME,
        directory=PROCESSED_DATA_DIR,
        add_timestamp=True,
    )

    # --- Zusammenfassung ---------------------------------------------------
    _print_header("DATENAKQUISITION ABGESCHLOSSEN")
    print(f"\nInstrumente:           {', '.join(SAMPLE_INSTRUMENTS.keys())}")
    print(
        f"Zeitraum:              {df_clean['Date'].min().date()} bis "
        f"{df_clean['Date'].max().date()}"
    )
    print(f"Preisbeobachtungen:    {len(df_clean):,}")
    print(f"Renditebeobachtungen:  {len(df_returns):,}")
    print("\nGespeicherte Dateien:")
    print(f"   • {output_path_prices.name}")
    print(f"   • {output_path_returns.name}")
    print(f"   • {metadata_path.name}")
    print(f"\nVerzeichnis: {PROCESSED_DATA_DIR}")
    print("Fertig.")

    return {
        "prices": df_clean,
        "returns": df_returns,
        "validation": validation_results,
        "metadata": metadata,
        "files": {
            "prices": output_path_prices,
            "returns": output_path_returns,
            "metadata": metadata_path,
        },
    }


if __name__ == "__main__":
    main()
