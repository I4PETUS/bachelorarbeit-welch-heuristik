"""I/O-Utilities: DataFrame- und Metadaten-Export für die Datenaufbereitung."""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .config import (
    CSV_ENCODING,
    CSV_SEPARATOR,
    EXPORT_DATE_FORMAT,
    PROCESSED_DATA_DIR,
)


def save_dataframe(
    df: pd.DataFrame,
    filename: str,
    directory: Optional[Path] = None,
    add_timestamp: bool = True,
    file_format: str = "csv",
    index: bool = False,
    **kwargs,
) -> Path:
    """Speichert einen DataFrame als CSV, Excel, Parquet oder Pickle."""
    if directory is None:
        directory = PROCESSED_DATA_DIR

    if add_timestamp:
        timestamp = datetime.now().strftime(EXPORT_DATE_FORMAT)
        filename = f"{filename}_{timestamp}"

    if file_format == "csv":
        filepath = directory / f"{filename}.csv"
        df.to_csv(
            filepath,
            index=index,
            encoding=kwargs.pop("encoding", CSV_ENCODING),
            sep=kwargs.pop("sep", CSV_SEPARATOR),
            **kwargs,
        )
    elif file_format == "excel":
        filepath = directory / f"{filename}.xlsx"
        df.to_excel(filepath, index=index, **kwargs)
    elif file_format == "parquet":
        filepath = directory / f"{filename}.parquet"
        df.to_parquet(filepath, index=index, **kwargs)
    elif file_format == "pickle":
        filepath = directory / f"{filename}.pkl"
        df.to_pickle(filepath, **kwargs)
    else:
        raise ValueError(f"Unbekanntes Format: {file_format}")

    print(f"Daten gespeichert: {filepath}")
    return filepath


def save_metadata(
    metadata: Dict,
    filename: str = "metadata",
    directory: Optional[Path] = None,
    add_timestamp: bool = True,
) -> Path:
    """Speichert Metadaten als JSON (Datetime-/Timestamp-Felder werden ISO-serialisiert)."""
    if directory is None:
        directory = PROCESSED_DATA_DIR

    if add_timestamp:
        timestamp = datetime.now().strftime(EXPORT_DATE_FORMAT)
        filename = f"{filename}_{timestamp}"

    filepath = directory / f"{filename}.json"

    def _serialize(obj):
        if isinstance(obj, (datetime, pd.Timestamp)):
            return obj.isoformat()
        raise TypeError(f"Typ {type(obj)} ist nicht JSON-serialisierbar")

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=_serialize)

    print(f"Metadaten gespeichert: {filepath}")
    return filepath
