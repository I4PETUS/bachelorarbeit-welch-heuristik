"""Datenaufbereitung: LSEG-Download, Bereinigung und I/O-Helfer für die Welch-Analyse.

Module:
    config           — Pfade, Stichproben-Instrumente, Pandas/Plot-Defaults
    lseg_data        — `LSEGDataFetcher`: Session-Management & Historical Data API
    preprocessing    — `clean_data`, `validate_data`, Resample-/Fill-Helfer
    io_utils         — `save_dataframe`, `save_metadata`
    run_acquisition  — Entry Point (`python -m data_pipeline`)
"""

__version__ = "1.0.0"
