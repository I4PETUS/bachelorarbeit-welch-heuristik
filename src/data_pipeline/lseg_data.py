"""
LSEG Workspace Datenabfrage-Modul.

Enthält Funktionen zum Verbinden mit LSEG Workspace und zum Abrufen
von historischen Preisdaten.
"""

import os
from typing import List, Optional, Union
from datetime import datetime
import pandas as pd
import refinitiv.data as rd
from refinitiv.data.content import historical_pricing
from dotenv import load_dotenv

from .config import DEFAULT_FIELDS, DEFAULT_START_DATE, DEFAULT_END_DATE, TR_FIELDS

class LSEGDataFetcher:
    """
    Klasse zur Verwaltung der LSEG Workspace Verbindung und Datenabfrage.
    
    Beispiel:
        >>> fetcher = LSEGDataFetcher()
        >>> fetcher.open_session()
        >>> df = fetcher.fetch_historical_data([".SSMI", ".SSPI"])
        >>> fetcher.close_session()
        
    Oder als Context Manager:
        >>> with LSEGDataFetcher() as fetcher:
        ...     df = fetcher.fetch_historical_data([".SSMI"])
    """
    
    def __init__(self, app_key: Optional[str] = None):
        """
        Initialisiert den DataFetcher.
        
        Args:
            app_key: LSEG App Key. Falls None, wird aus .env geladen.
        """
        if app_key is None:
            load_dotenv()
            app_key = os.getenv("RD_APP_KEY")
        
        if not app_key:
            raise RuntimeError(
                "❌ RD_APP_KEY nicht gefunden. "
                "Bitte in .env-Datei setzen oder als Parameter übergeben."
            )
        
        self.app_key = app_key
        self._session_open = False
    
    def open_session(self) -> None:
        """Öffnet eine LSEG Workspace Session."""
        if self._session_open:
            print("⚠️  Session ist bereits geöffnet")
            return
        
        print("Öffne LSEG DesktopSession...")
        rd.open_session(app_key=self.app_key)
        self._session_open = True
        print("✅ Verbindung erfolgreich")
    
    def close_session(self) -> None:
        """Schließt die LSEG Workspace Session."""
        if not self._session_open:
            print("⚠️  Keine offene Session vorhanden")
            return
        
        rd.close_session()
        self._session_open = False
        print("✅ Session geschlossen")
    
    def __enter__(self):
        """Context Manager Eintritt."""
        self.open_session()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context Manager Austritt."""
        self.close_session()
        return False
    
    def fetch_historical_data(
        self,
        rics: Union[str, List[str]],
        fields: Optional[List[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        validate: bool = True
    ) -> pd.DataFrame:
        """
        Ruft historische Preisdaten von LSEG Workspace ab.
        
        Args:
            rics: RIC-Code(s) der Instrumente (z.B. ".SSMI" oder [".SSMI", ".SSPI"])
            fields: Liste der abzurufenden Felder (Standard: ["TRDPRC_1"])
            start_date: Startdatum im Format "YYYY-MM-DD" (Standard: aus config)
            end_date: Enddatum im Format "YYYY-MM-DD" (Standard: heute)
            validate: Ob die Daten validiert werden sollen
        
        Returns:
            DataFrame mit Spalten: Date, Instrument, Close (und weitere Felder)
        
        Raises:
            RuntimeError: Wenn keine Session geöffnet ist oder Daten leer sind
        """
        if not self._session_open:
            raise RuntimeError(
                "❌ Keine offene Session. Bitte zuerst open_session() aufrufen."
            )
        
        # Parameter vorbereiten
        if isinstance(rics, str):
            rics = [rics]
        
        if fields is None:
            fields = DEFAULT_FIELDS.copy()
        
        if start_date is None:
            start_date = DEFAULT_START_DATE
        
        if end_date is None:
            end_date = DEFAULT_END_DATE
        
        print(f"Lade Daten für {len(rics)} Instrument(e)...")
        print(f"RICs: {', '.join(rics)}")
        print(f"Zeitraum: {start_date} bis {end_date}")
        print(f"Felder: {', '.join(fields)}")
        
        # Prüfen ob TR-Felder verwendet werden (diese benötigen get_history API)
        uses_tr_fields = any(field.startswith("TR.") for field in fields)
        
        if uses_tr_fields:
            # Für TR-Felder: get_history API verwenden
            print("Verwende rd.get_history() API für TR-Felder...")
            response = rd.get_history(
                universe=rics,
                fields=fields,
                start=start_date,
                end=end_date
            )
        else:
            # Für Standard-Felder: historical_pricing API
            response = historical_pricing.summaries.Definition(
                universe=rics,
                fields=fields,
                start=start_date,
                end=end_date
            ).get_data()
        
        # Daten extrahieren
        if hasattr(response, "data") and hasattr(response.data, "df"):
            df_raw = response.data.df
        else:
            df_raw = response
        
        # Validierung
        if validate:
            if df_raw is None or df_raw.empty:
                err = getattr(response, "errors", None) if response else None
                raise RuntimeError(
                    f"❌ Leere Antwort erhalten. "
                    f"Prüfe Entitlements, RIC oder Netzwerk. Details: {err}"
                )
        
        print(f"✅ Daten abgerufen: {df_raw.shape}")
        
        # Datenstruktur normalisieren
        df = self._normalize_dataframe(df_raw, rics)
        
        print(f"Zeitraum: {df['Date'].min()} bis {df['Date'].max()}")
        
        return df
    
    def _normalize_dataframe(
        self, 
        df_raw: pd.DataFrame, 
        rics: List[str]
    ) -> pd.DataFrame:
        """
        Normalisiert die Datenstruktur von LSEG Workspace.
        
        Args:
            df_raw: Rohdaten von LSEG
            rics: Liste der abgefragten RICs
        
        Returns:
            Normalisierter DataFrame mit Spalten: Date, Instrument, Close
        """
        # MultiIndex auflösen falls vorhanden (typisch für rd.get_history)
        if isinstance(df_raw.columns, pd.MultiIndex):
            # Fall 1: MultiIndex Spalten mit Date im Index
            # Index zu Spalte machen
            df = df_raw.reset_index()
            
            # Spalten haben jetzt MultiIndex-Namen, z.B. ('Instrument', 'Field')
            # Umwandeln in Long-Format
            df_list = []
            for ric in rics:
                # Extrahiere Daten für diesen RIC
                if ric in df_raw.columns.get_level_values(0):
                    df_ric = df[[col for col in df.columns if col == 'Date' or (isinstance(col, tuple) and col[0] == ric)]].copy()
                    # Spalten flatten
                    df_ric.columns = ['Date' if col == 'Date' else col[1] for col in df_ric.columns]
                    df_ric['Instrument'] = ric
                    df_list.append(df_ric)
            
            if df_list:
                df = pd.concat(df_list, ignore_index=True)
            else:
                # Fallback: Standard melt
                df = df_raw.reset_index()
                df.columns = ['Date'] + [f"{col[0]}_{col[1]}" if isinstance(col, tuple) else col for col in df.columns[1:]]
        # Prüfen ob bereits im Long-Format
        elif "Date" in df_raw.columns:
            # Daten sind bereits im richtigen Format
            df = df_raw.copy()
            
            # Sicherstellen, dass Instrument-Spalte vorhanden ist
            if "Instrument" not in df.columns:
                # Daten sind im Wide-Format: RICs als Spalten
                ric_columns = [col for col in df.columns if col != "Date"]
                if ric_columns:
                    df = df.melt(
                        id_vars=["Date"],
                        value_vars=ric_columns,
                        var_name="Instrument",
                        value_name="Close"
                    )
        else:
            # Fall 2: Einfache Spalten
            # Prüfen ob die Spalten RIC-Codes sind (mehrere RICs im Wide-Format)
            if len(rics) > 1 and all(ric in df_raw.columns for ric in rics):
                # Wide-Format: Spalten sind RICs, Index ist Date
                # Konvertiere zu Long-Format
                df = df_raw.reset_index()
                df = df.melt(
                    id_vars=["Date"],
                    value_vars=rics,
                    var_name="Instrument",
                    value_name="Close"
                )
            else:
                # Einzelnes RIC oder bereits normalisiertes Format
                # Sicherstellen, dass Date eine Spalte ist
                if "Date" not in df_raw.columns:
                    if getattr(df_raw.index, "name", None) == "Date":
                        df = df_raw.reset_index()
                    else:
                        df = df_raw.copy()
                        df["Date"] = df.index
                else:
                    df = df_raw.copy()
                
                # Falls kein Instrument vorhanden (einzelnes RIC), ergänzen
                if "Instrument" not in df.columns:
                    if len(rics) == 1:
                        df["Instrument"] = rics[0]
                    else:
                        raise ValueError(
                            "Mehrere RICs abgefragt, aber keine Instrument-Spalte vorhanden"
                        )
        
        # Standardisierte Spaltennamen
        if "TRDPRC_1" in df.columns:
            df = df.rename(columns={"TRDPRC_1": "Close"})
        elif "TR.PriceClose" in df.columns:
            df = df.rename(columns={"TR.PriceClose": "Close"})
        elif "Price Close" in df.columns:
            df = df.rename(columns={"Price Close": "Close"})
        
        return df


def fetch_data(
    rics: Union[str, List[str]],
    fields: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """
    Convenience-Funktion zum Abrufen von Daten mit automatischem Session-Management.
    
    Args:
        rics: RIC-Code(s) der Instrumente
        fields: Liste der abzurufenden Felder
        start_date: Startdatum im Format "YYYY-MM-DD"
        end_date: Enddatum im Format "YYYY-MM-DD"
    
    Returns:
        DataFrame mit historischen Preisdaten
    
    Beispiel:
        >>> df = fetch_data(".SSMI", start_date="2020-01-01")
    """
    with LSEGDataFetcher() as fetcher:
        return fetcher.fetch_historical_data(
            rics=rics,
            fields=fields,
            start_date=start_date,
            end_date=end_date
        )
