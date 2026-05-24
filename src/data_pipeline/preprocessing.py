"""
Datenbereinigung und -transformation.

Enthält Funktionen zur Bereinigung von Finanzdaten, Entfernung von Duplikaten,
Behandlung fehlender Werte und Datenvalidierung.
"""

import pandas as pd
import numpy as np
from typing import Optional, List


def clean_data(
    df: pd.DataFrame,
    date_column: str = "Date",
    price_column: str = "Close",
    instrument_column: str = "Instrument",
    drop_na: bool = True,
    remove_duplicates: bool = True,
    sort_data: bool = True,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Bereinigt Finanzdaten durch Entfernung von Duplikaten und fehlenden Werten.
    
    Args:
        df: Eingabe-DataFrame
        date_column: Name der Datumsspalte
        price_column: Name der Preisspalte
        instrument_column: Name der Instrumentenspalte
        drop_na: Ob Zeilen mit fehlenden Preisen entfernt werden sollen
        remove_duplicates: Ob Duplikate entfernt werden sollen
        sort_data: Ob Daten sortiert werden sollen
        verbose: Ob Statusmeldungen ausgegeben werden sollen
    
    Returns:
        Bereinigter DataFrame
    """
    df = df.copy()
    
    if verbose:
        print(f"Eingangsdaten: {df.shape}")
    
    # Datum konvertieren
    df[date_column] = pd.to_datetime(df[date_column], errors="coerce")
    
    # Fehlende Werte prüfen
    if verbose:
        null_counts = df.isnull().sum()
        if null_counts.any():
            print("\nFehlende Werte:")
            print(null_counts[null_counts > 0])
    
    # Fehlende Preise entfernen
    if drop_na:
        rows_before = len(df)
        df = df.dropna(subset=[price_column])
        rows_removed = rows_before - len(df)
        if verbose and rows_removed > 0:
            print(f"Entfernte Zeilen mit fehlenden Preisen: {rows_removed}")
    
    # Duplikate entfernen
    if remove_duplicates:
        rows_before = len(df)
        df = df.drop_duplicates(
            subset=[instrument_column, date_column],
            keep="last"
        )
        rows_removed = rows_before - len(df)
        if verbose and rows_removed > 0:
            print(f"Entfernte Duplikate: {rows_removed}")
    
    # Sortieren
    if sort_data:
        df = df.sort_values([instrument_column, date_column]).reset_index(drop=True)
    
    if verbose:
        print(f"\n✅ Bereinigte Daten: {df.shape}")
        print(f"Zeitraum: {df[date_column].min().date()} bis {df[date_column].max().date()}")
        print(f"Instrumente: {df[instrument_column].nunique()}")
    
    return df


def validate_data(
    df: pd.DataFrame,
    date_column: str = "Date",
    price_column: str = "Close",
    instrument_column: str = "Instrument",
    min_observations: int = 100,
    check_negative_prices: bool = True,
    check_zero_prices: bool = True,
    check_outliers: bool = True,
    outlier_std_threshold: float = 10.0
) -> dict:
    """
    Validiert Finanzdaten auf Qualitätsprobleme.
    
    Args:
        df: Zu validierender DataFrame
        date_column: Name der Datumsspalte
        price_column: Name der Preisspalte
        instrument_column: Name der Instrumentenspalte
        min_observations: Minimale Anzahl Beobachtungen pro Instrument
        check_negative_prices: Ob auf negative Preise geprüft werden soll
        check_zero_prices: Ob auf Null-Preise geprüft werden soll
        check_outliers: Ob auf Ausreißer geprüft werden soll
        outlier_std_threshold: Schwellenwert für Ausreißer (in Standardabweichungen)
    
    Returns:
        Dictionary mit Validierungsergebnissen und Warnungen
    """
    issues = {
        "warnings": [],
        "errors": [],
        "info": {}
    }
    
    # Grundlegende Statistiken
    issues["info"]["total_rows"] = len(df)
    issues["info"]["instruments"] = df[instrument_column].nunique()
    issues["info"]["date_range"] = (
        df[date_column].min().date(),
        df[date_column].max().date()
    )
    
    # Prüfung pro Instrument
    for instrument in df[instrument_column].unique():
        inst_data = df[df[instrument_column] == instrument]
        n_obs = len(inst_data)
        
        # Minimale Beobachtungen
        if n_obs < min_observations:
            issues["warnings"].append(
                f"{instrument}: Nur {n_obs} Beobachtungen (< {min_observations})"
            )
        
        prices = inst_data[price_column]
        
        # Negative Preise
        if check_negative_prices:
            negative_count = (prices < 0).sum()
            if negative_count > 0:
                issues["errors"].append(
                    f"{instrument}: {negative_count} negative Preise gefunden"
                )
        
        # Null-Preise
        if check_zero_prices:
            zero_count = (prices == 0).sum()
            if zero_count > 0:
                issues["warnings"].append(
                    f"{instrument}: {zero_count} Null-Preise gefunden"
                )
        
        # Ausreißer (basierend auf täglichen Returns)
        if check_outliers and n_obs > 1:
            returns = prices.pct_change().dropna()
            if len(returns) > 0:
                mean_ret = returns.mean()
                std_ret = returns.std()
                outliers = returns[np.abs(returns - mean_ret) > outlier_std_threshold * std_ret]
                if len(outliers) > 0:
                    issues["warnings"].append(
                        f"{instrument}: {len(outliers)} potenzielle Ausreißer "
                        f"(>{outlier_std_threshold}σ)"
                    )
    
    return issues


def print_validation_report(validation_results: dict) -> None:
    """
    Gibt einen formatierten Validierungsbericht aus.
    
    Args:
        validation_results: Ergebnisse von validate_data()
    """
    print("=" * 60)
    print("DATENVALIDIERUNGSBERICHT")
    print("=" * 60)
    
    info = validation_results["info"]
    print(f"\n📊 Übersicht:")
    print(f"  Zeilen: {info['total_rows']}")
    print(f"  Instrumente: {info['instruments']}")
    print(f"  Zeitraum: {info['date_range'][0]} bis {info['date_range'][1]}")
    
    errors = validation_results["errors"]
    if errors:
        print(f"\n❌ Fehler ({len(errors)}):")
        for error in errors:
            print(f"  • {error}")
    else:
        print("\n✅ Keine kritischen Fehler gefunden")
    
    warnings = validation_results["warnings"]
    if warnings:
        print(f"\n⚠️  Warnungen ({len(warnings)}):")
        for warning in warnings:
            print(f"  • {warning}")
    else:
        print("\n✅ Keine Warnungen")
    
    print("=" * 60)


def resample_to_frequency(
    df: pd.DataFrame,
    frequency: str = "D",
    date_column: str = "Date",
    price_column: str = "Close",
    instrument_column: str = "Instrument",
    aggregation: str = "last"
) -> pd.DataFrame:
    """
    Resampled Daten auf eine bestimmte Frequenz.
    
    Args:
        df: Eingabe-DataFrame
        frequency: Pandas-Frequenz-String (z.B. "D", "W", "M", "Q", "Y")
        date_column: Name der Datumsspalte
        price_column: Name der Preisspalte
        instrument_column: Name der Instrumentenspalte
        aggregation: Aggregationsmethode ("last", "first", "mean", "median")
    
    Returns:
        Resampled DataFrame
    """
    df = df.copy()
    df = df.set_index(date_column)
    
    # Aggregationsfunktion wählen
    agg_func = {
        "last": "last",
        "first": "first",
        "mean": "mean",
        "median": "median"
    }.get(aggregation, "last")
    
    # Pro Instrument resamplen
    resampled_dfs = []
    for instrument in df[instrument_column].unique():
        inst_data = df[df[instrument_column] == instrument]
        resampled = inst_data[[price_column]].resample(frequency).agg(agg_func)
        resampled[instrument_column] = instrument
        resampled_dfs.append(resampled)
    
    result = pd.concat(resampled_dfs).reset_index()
    result = result.dropna(subset=[price_column])
    
    return result


def fill_missing_dates(
    df: pd.DataFrame,
    date_column: str = "Date",
    price_column: str = "Close",
    instrument_column: str = "Instrument",
    method: str = "ffill"
) -> pd.DataFrame:
    """
    Füllt fehlende Handelstage mit Forward-Fill oder anderen Methoden.
    
    Args:
        df: Eingabe-DataFrame
        date_column: Name der Datumsspalte
        price_column: Name der Preisspalte
        instrument_column: Name der Instrumentenspalte
        method: Füllmethode ("ffill", "bfill", "interpolate")
    
    Returns:
        DataFrame mit gefüllten Daten
    """
    df = df.copy()
    df = df.set_index(date_column)
    
    filled_dfs = []
    for instrument in df[instrument_column].unique():
        inst_data = df[df[instrument_column] == instrument]
        
        # Vollständigen Datumsbereich erstellen
        date_range = pd.date_range(
            start=inst_data.index.min(),
            end=inst_data.index.max(),
            freq="D"
        )
        inst_data = inst_data.reindex(date_range)
        inst_data[instrument_column] = instrument
        
        # Fehlende Werte füllen
        if method == "ffill":
            inst_data[price_column] = inst_data[price_column].ffill()
        elif method == "bfill":
            inst_data[price_column] = inst_data[price_column].bfill()
        elif method == "interpolate":
            inst_data[price_column] = inst_data[price_column].interpolate()
        
        filled_dfs.append(inst_data)
    
    result = pd.concat(filled_dfs).reset_index()
    result = result.rename(columns={"index": date_column})
    
    return result
