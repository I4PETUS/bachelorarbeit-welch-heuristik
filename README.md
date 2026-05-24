# Welch-Heuristik für «fat-tailed» Aktienrenditen

Begleitcode zur Bachelorarbeit *"Welchs Heuristik für «fat-tailed» Aktienrenditen: Wie gut funktioniert sie am Schweizer Aktienmarkt?"*.
Geprüft wird die Heuristik

> Z' = −1.25 − ln(−Z)

empirisch am Swiss Performance Index (SPI TR) sowie an drei Schweizer
Blue Chips (Roche, UBS, Nestlé) für den Zeitraum 2000–2026.

## Repo-Struktur

```
.
├── src/
│   ├── data_pipeline/    LSEG-Datenabfrage, Bereinigung, I/O
│   └── welch/            Welch-Transformation, F1–F3, Bootstrap, Figuren
├── data/processed/       Aufbereitete Renditedaten (gitignored)
├── output/               Ergebnis-CSVs (gitignored)
├── requirements.txt
└── pyproject.toml
```

## Setup

```bash
git clone https://github.com/I4PETUS/bachelorarbeit-welch-heuristik
cd bachelorarbeit-welch-heuristik

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                    # installiert Pakete + Abhängigkeiten

cp .env.example .env                # RD_APP_KEY für den LSEG-Workspace eintragen
```

`pip install -e .` macht die beiden Pakete `data_pipeline` und `welch` projektweit
importierbar — die Skripte und das Notebook funktionieren danach ohne
`sys.path`-Anpassungen.

## Reproduktion

Die Pipeline läuft in zwei Schritten:

```bash
# 1) Daten laden und aufbereiten (benötigt Refinitiv-Workspace-Zugang)
python -m data_pipeline
#  -> data/processed/sample_instruments_prices_<heute>.csv
#  -> data/processed/sample_instruments_returns_<heute>.csv
#  -> data/processed/sample_instruments_metadata_<heute>.json

# 2) Welch-Analyse: erzeugt alle Figuren und drei Zusammenfassungs-CSVs
python -m welch
#  -> thesis/figures/{regression_scatter,return_dist,subsample,tail_prob,threshold_sens}_*.{pdf,png}
#  -> output/welch_analysis_summary.csv
#  -> output/robustness_threshold_sensitivity.csv
#  -> output/robustness_plotting_position.csv
```

`python -m data_pipeline` lädt SPI TR + Roche / UBS / Nestlé für den in der
Bachelorarbeit dokumentierten Stichtag-Zeitraum 2000-01-01 bis 2026-04-02
(Stichtag der Datenziehung: 2026-04-03). Diese Werte sind in
`data_pipeline.config` als `SAMPLE_START_DATE` und `SAMPLE_END_DATE` fixiert,
damit Wiederholungsläufe denselben Zeitraum abfragen. Abweichende Zeiträume
via `DATA_START_DATE` / `DATA_END_DATE` als Umgebungsvariable (Format
`YYYY-MM-DD`). Für eine interaktive Variante des gleichen Ablaufs siehe
`notebooks/01_data_acquisition.ipynb`.

> **Hinweis zur Reproduktion:** Da Vendor-Daten (LSEG) nachträglich revidiert
> werden können, ist eine *bit-genaue* Wiederherstellung des Originalabzugs
> nicht garantiert. Das Repository veröffentlicht die LSEG-Daten aus
> Lizenzgründen nicht; Reproduzierbarkeit wird über die deterministische
> Pipeline (`src/data_pipeline/`) und den fixierten Stichtag sichergestellt.

`python -m welch` greift standardmässig auf die jüngste Datei
`sample_instruments_returns_*.csv` unter `data/processed/` zu;
mit `WELCH_DATA_PATH=/pfad/zu.csv python -m welch` lässt sich eine
abweichende Eingabe wählen.

## Daten

Die Rohdaten stammen aus dem **LSEG Workspace (Refinitiv)** und benötigen einen
gültigen App-Key. Aus Lizenzgründen sind weder Roh- noch aufbereitete Daten im
Repo eingecheckt; das Notebook bezieht sie bei jeder Ausführung neu. Wer die
Analyse ohne Refinitiv-Zugang nachvollziehen möchte, kann die
gespeicherten Figuren in `thesis/figures/` einsehen oder eine kompatible CSV
mit den Spalten `Date`, `Instrument`, `Log_Return` selbst bereitstellen.

## Thesis

Die Quarto-Quellen für die Bachelorarbeit liegen unter `thesis/`. Rendern via:

```bash
cd thesis && quarto render thesis.qmd
```

`thesis.qmd` bindet `src/welch/core.py` direkt als Listing in den Anhang ein.
