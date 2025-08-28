# PyVolaSim: Simulation von ETF-Anlagestrategien

## Überblick

Dieses Projekt wurde im Rahmen einer Bachelorarbeit entwickelt und dient der automatisierten Analyse und Simulation von ETF-Anlagestrategien. Es nutzt die Alpha Vantage API zur Beschaffung historischer Kursdaten, berechnet Volatilitäts-Rankings und vergleicht die Performance einer passiven Dollar-Cost-Averaging (DCA) Strategie mit einer aktiven, auf dem Exponential Moving Average (EMA) basierenden Strategie.

Die detaillierte Beschreibung der Methodik und der Ergebnisse befindet sich in der zugehörigen Bachelorarbeit.

## Kernkomponenten

* `main.py`: Hauptskript zur Steuerung des gesamten Analyse-Workflows.
* `data_utils.py`: Funktionen für den Datenabruf und die -verarbeitung.
* `trading_strategies.py`: Implementierung der DCA- und EMA-Strategien.
* `analysis_and_viz.py`: Funktionen zur Performance-Berechnung und Visualisierung.
* `config.json`: Zentrale Konfigurationsdatei für alle Parameter.
* `requirements.txt`: Liste der notwendigen Python-Abhängigkeiten.

## Setup & Ausführung

1.  **Abhängigkeiten installieren:** Es wird empfohlen, eine virtuelle Umgebung zu verwenden.
    ```bash
    # Virtuelle Umgebung erstellen und aktivieren
    python -m venv venv
    # Windows: .\venv\Scripts\activate | macOS/Linux: source venv/bin/activate
    
    # Pakete installieren
    pip install -r requirements.txt
    ```

2.  **API-Schlüssel einrichten (Zwingend erforderlich):**
    **Das Skript nutzt für den Abruf der historischen Daten den `TIME_SERIES_DAILY_ADJUSTED`-Endpunkt, welcher laut Alpha Vantage eine Premium-Funktion ist. Ohne einen Premium-Schlüssel wird die Ausführung ab Schritt 2 fehlschlagen.**
    
    Erstellen Sie eine `.env`-Datei im Hauptverzeichnis und fügen Sie Ihren Schlüssel ein:
    ```
    API_KEY=IHR_PREMIUM_API_SCHLUESSEL
    ```

3.  **Skript ausführen:** Das Skript wird über die Kommandozeile gesteuert. Eine Übersicht aller verfügbaren Befehle erhalten Sie mit:
    ```bash
    python main.py --help
    ```