import pandas as pd
import pytest
import logging
from pathlib import Path

# Import der Funktionen, die getestet werden
from data_utils import (
    calculate_volatility_and_rank, 
    filter_etfs_from_list, 
    process_etf_data, 
    prepare_simulation_dataframe, 
    select_etfs_by_sweep_line
)

def test_calculate_volatility_and_rank_exclusion_logic(volatility_test_df, sample_config, tmp_path):
    """
    Testet die `calculate_volatility_and_rank` Funktion, insbesondere die Logik
    zum Ausschließen von ETFs basierend auf den Kriterien in der Konfiguration
    sowie die Erstellung der Log-Dateien.
    """
    # Arrange: Die Testdaten und Konfiguration kommen von den Fixtures.
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    # Act: Rufe die zu testende Funktion auf. Da list_type optional ist, testen wir den Standardfall (ohne list_type).
    result_df = calculate_volatility_and_rank(volatility_test_df, sample_config, output_dir=log_dir)
    
    # Assert: Überprüfe, ob das Ergebnis-DataFrame den Erwartungen entspricht.
    # 1. Es sollte nur ein ETF übrig bleiben (ETF_A).
    assert len(result_df) == 1
    # 2. Der verbleibende ETF sollte 'ETF_A' sein.
    assert result_df['Symbol'].iloc[0] == 'ETF_A'
    # 3. Der Rang des verbleibenden ETFs muss 1 sein.
    assert result_df['Rang'].iloc[0] == 1

    # 4. Überprüfe die erstellten Log-Dateien für Ausschlüsse.
    # Die Dateinamen sollten das 'step3_' Präfix haben, da list_type=None im Aufruf (Standard)
    # dazu führt, dass kein Typ-Suffix angehängt wird (z.B. _active.txt).
    assert (log_dir / "step3_volatility_exclusion_zero_volatility.txt").exists()
    assert (log_dir / "step3_volatility_exclusion_too_few_returns.txt").exists()
    assert (log_dir / "step3_volatility_exclusion_nan_volatility.txt").exists()

    # Überprüfe den Inhalt der Log-Dateien stichprobenartig
    # WICHTIG: Füge encoding='utf-8' beim Lesen hinzu, um Codierungsfehler bei Umlauten zu vermeiden.
    with open(log_dir / "step3_volatility_exclusion_zero_volatility.txt", 'r', encoding='utf-8') as f:
        content = f.read()
        assert "ETF_B" in content
        assert "1 Symbole ausgeschlossen. Grund: Volatilität <= 0 (konstante Preise)" in content

    with open(log_dir / "step3_volatility_exclusion_too_few_returns.txt", 'r', encoding='utf-8') as f:
        content = f.read()
        assert "ETF_C" in content
        assert "1 Symbole ausgeschlossen. Grund: Zu wenige Renditen" in content

    with open(log_dir / "step3_volatility_exclusion_nan_volatility.txt", 'r', encoding='utf-8') as f:
        content = f.read()
        assert "ETF_D" in content
        assert "1 Symbole ausgeschlossen. Grund: NaN-Volatilität (nicht genügend Daten)" in content


def test_filter_etfs_from_list_logic(mock_api_listing_data):
    """
    Testet, ob die `filter_etfs_from_list` Funktion korrekt nach
    assetType 'ETF' und exchange 'NYSE ARCA' filtert.
    """
    # Arrange: Hole die simulierten API-Daten von der Fixture
    active_data, inactive_data = mock_api_listing_data

    # Act: Rufe die zu testende Funktion auf (ohne log_output_dir, da hier nur Filterlogik getestet wird)
    filtered_active, filtered_inactive = filter_etfs_from_list(active_data, inactive_data)

    # Assert: Überprüfe die Ergebnisse
    # 1. Der aktive DataFrame sollte genau einen Eintrag haben.
    assert len(filtered_active) == 1
    # 2. Das Symbol dieses Eintrags muss 'ARCA_ETF' sein.
    assert filtered_active['symbol'].iloc[0] == 'ARCA_ETF'
    # 3. Der inaktive DataFrame sollte leer sein.
    assert filtered_inactive.empty

def test_filter_etfs_from_list_with_integrity_checks(dirty_api_listing_data, tmp_path):
    """
    Testet die `filter_etfs_from_list` Funktion mit "schmutzigen" Daten,
    um die Korrektheit der Datenintegritäts-Checks und die Erstellung der Log-Dateien zu validieren.
    """
    # Arrange
    active_raw, inactive_raw = dirty_api_listing_data
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    # Act
    cleaned_active_df, cleaned_inactive_df = filter_etfs_from_list(active_raw, inactive_raw, log_output_dir=log_dir)

    # Assert
    
    # 1. Eindeutigkeit: 'DUPLICATE' sollte aus beiden Listen entfernt worden sein.
    all_symbols = pd.concat([cleaned_active_df['symbol'], cleaned_inactive_df['symbol']])
    assert not all_symbols.duplicated().any(), "Duplikate wurden nicht entfernt."
    assert 'DUPLICATE' not in all_symbols.values
    assert (log_dir / "step1_listing_integrity_duplicate_symbols.txt").exists()
    with open(log_dir / "step1_listing_integrity_duplicate_symbols.txt", 'r', encoding='utf-8') as f:
        assert "DUPLICATE" in f.read()

    # 2. Logik für Delisting-Datum
    # 'ACTIVE_DELISTED' sollte aus der aktiven Liste entfernt worden sein.
    assert 'ACTIVE_DELISTED' not in cleaned_active_df['symbol'].values
    assert (log_dir / "step1_listing_integrity_active_with_delisting_date.txt").exists()
    with open(log_dir / "step1_listing_integrity_active_with_delisting_date.txt", 'r', encoding='utf-8') as f:
        assert "ACTIVE_DELISTED" in f.read()

    # 'INACTIVE_NODATE' sollte aus der inaktiven Liste entfernt worden sein.
    assert 'INACTIVE_NODATE' not in cleaned_inactive_df['symbol'].values
    assert (log_dir / "step1_listing_integrity_inactive_without_delisting_date.txt").exists()
    with open(log_dir / "step1_listing_integrity_inactive_without_delisting_date.txt", 'r', encoding='utf-8') as f:
        assert "INACTIVE_NODATE" in f.read()

    # 3. IPO-Datum vor Delisting-Datum
    # 'TIME_TRAVELER' sollte aus der inaktiven Liste entfernt worden sein.
    assert 'TIME_TRAVELER' not in cleaned_inactive_df['symbol'].values
    assert (log_dir / "step1_listing_integrity_delisted_before_ipo.txt").exists()
    with open(log_dir / "step1_listing_integrity_delisted_before_ipo.txt", 'r', encoding='utf-8') as f:
        assert "TIME_TRAVELER" in f.read()

    # 4. Überprüfen, ob die "guten" ETFs noch da sind.
    assert 'GOOD_A' in cleaned_active_df['symbol'].values
    assert 'GOOD_I' in cleaned_inactive_df['symbol'].values
    assert len(cleaned_active_df) == 1, "Es sollte nur ein gültiger aktiver ETF übrig bleiben."
    assert len(cleaned_inactive_df) == 1, "Es sollte nur ein gültiger inaktiver ETF übrig bleiben."

def test_filter_etfs_from_list_statistical_output(mock_api_listing_data, caplog):
    """
    Testet, ob die statistischen Zusammenfassungen, die über das Logging-System
    ausgegeben werden, die korrekten Werte enthalten.
    """
    # Arrange
    active_raw, inactive_raw = mock_api_listing_data

    # Act: Rufe die Funktion auf und erfasse die Logging-Ausgaben auf INFO-Level.
    with caplog.at_level(logging.INFO):
        filter_etfs_from_list(active_raw, inactive_raw)

    # Assert: Überprüfe, ob die erwarteten Strings in den aufgefangenen Log-Nachrichten vorhanden sind.
    logged_messages_str = caplog.text # Der gesamte Text der Log-Nachrichten

    # Die Strings sind jetzt Teil eines größeren Log-Strings, der durch Zeilenumbrüche getrennt ist.
    # Wir prüfen, ob die spezifischen Informationszeilen im Gesamtlog enthalten sind.
    assert "--- ETF Listen-Zusammenfassung (Rohdaten) ---" in logged_messages_str
    assert "Gesamte aktive Einträge in Rohdaten: 3" in logged_messages_str
    assert "Gesamte inaktive Einträge in Rohdaten: 0" in logged_messages_str
    assert "Anzahl nach AssetType (Aktiv - Rohdaten):" in logged_messages_str
    assert "  Stock: 1" in logged_messages_str # Beachten Sie die Einrückung aus dem Code

    assert "--- ETF Listen-Zusammenfassung (Nur ETFs) ---" in logged_messages_str
    assert "Gesamte aktive ETFs: 2" in logged_messages_str
    assert "Anzahl nach Börse (Aktive ETFs):" in logged_messages_str

    assert "--- ETF Listen-Zusammenfassung (Gefilterte NYSE ARCA ETFs) ---" in logged_messages_str
    assert "Gesamte aktive NYSE ARCA ETFs: 1" in logged_messages_str
    assert "Gesamte inaktive NYSE ARCA ETFs: 0" in logged_messages_str
    
    assert "Gefiltert: 1 aktive NYSE ARCA ETFs und 0 inaktive." in logged_messages_str


def test_process_etf_data_with_mock_api(mocker, tmp_path, mock_daily_data_api_responses, caplog):
    """
    Testet die `process_etf_data` Funktion durch Mocking der API-Aufrufe.
    Stellt sicher, dass erfolgreiche Abrufe, Fehler- und Ratenlimit-Fälle korrekt behandelt werden,
    und dass die Logs und die abschließende Statistik korrekt sind.
    """
    # Arrange
    etf_list_path = tmp_path / "test_etf_list.csv"
    test_symbols = ["GOOD_ETF", "GOOD_ETF_LATE", "BAD_ETF", "RATE_LIMIT_ETF", "EMPTY_TIMESERIES_ETF"]
    pd.DataFrame({'symbol': test_symbols}).to_csv(etf_list_path, index=False)

    # Konfiguriert den Mock für die API-Funktion
    def mock_fetch(symbol, **kwargs):
        return mock_daily_data_api_responses.get(symbol)
    mocker.patch('data_utils.fetch_daily_adjusted_data', side_effect=mock_fetch)

    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    # Act: Rufe die zu testende Funktion auf und erfasse alle Log-Nachrichten.
    with caplog.at_level(logging.INFO): # Erfasse Nachrichten ab INFO-Level (inkl. WARNING, ERROR)
        result_df = process_etf_data(etf_list_path, api_key="mock_key", log_output_dir=log_dir)
        
    # Assert
    # 1. Das Ergebnis-DataFrame sollte nur die erfolgreich abgerufenen ETFs als Spalten haben.
    assert sorted(list(result_df.columns)) == ["GOOD_ETF", "GOOD_ETF_LATE"]
    # Der Index sollte alle Tage von der frühesten bis zur spätesten Antwort abdecken.
    assert len(result_df) == 3 # 2023-01-01, 2023-01-02, 2023-01-03

    # 2. Überprüfe die korrekte Platzierung der Daten und die Handhabung von NaNs.
    assert result_df["GOOD_ETF"].iloc[0] == 100.0
    assert result_df["GOOD_ETF"].iloc[1] == 101.0
    assert pd.isna(result_df["GOOD_ETF_LATE"].iloc[0]) # ETF_LATE hat am ersten Tag keine Daten
    assert result_df["GOOD_ETF_LATE"].iloc[1] == 200.0

    # 3. Die Log-Datei für fehlgeschlagene Abrufe sollte erstellt worden sein und die richtigen Symbole enthalten.
    # Der Dateiname sollte das 'step2_' Präfix und den 'unknown' list_type-Suffix enthalten.
    failed_log_path = log_dir / "step2_price_fetch_failed_unknown_symbols.txt"
    assert failed_log_path.exists()
    
    with open(failed_log_path, 'r', encoding='utf-8') as f:
        content = f.read()
        assert "BAD_ETF" in content
        assert "RATE_LIMIT_ETF" in content
        assert "EMPTY_TIMESERIES_ETF" in content
        assert "Gesamt ETFs: 5" in content # Überprüfe auch die Kopfzeilen des Logfiles
        assert "Fehlgeschlagen: 3" in content
        assert "Erfolgreich: 2" in content

    # 4. Überprüfe die statistische Zusammenfassungs-Meldung in den aufgefangenen Logs.
    logged_messages = caplog.messages # Liste der reinen Log-Nachrichten-Strings

    expected_summary_log_message = "ETF-Abruf-Statistik: 2 erfolgreich, 3 fehlgeschlagen, 5 insgesamt."
    assert expected_summary_log_message in logged_messages # Prüfe, ob die Zusammenfassung in den Nachrichtenliste ist

    # Prüfe auch auf die spezifischen Fehler- und Warnmeldungen, die geloggt wurden
    assert "API Fehler für BAD_ETF: Invalid API call. Please check your parameters." in logged_messages
    assert "API Ratenlimit-Hinweis für RATE_LIMIT_ETF: Thank you for using Alpha Vantage! Our standard API call frequency is 5 calls per minute and 500 calls per day." in logged_messages
    assert "Fehler beim Abruf oder Parsen der Daten für EMPTY_TIMESERIES_ETF. Antwort: {'Meta Data': {'2. Symbol': 'EMPTY_TIMESERIES_ETF'}, 'Time Series (Daily)': {}}" in logged_messages


def test_prepare_simulation_dataframe_calculations_and_structure(simulation_data_input):
    """
    Testet `prepare_simulation_dataframe` auf:
    1. Korrekte Struktur und Spaltenbenennung nach der Vorbereitung.
    2. Korrekte Berechnung der EMA-Werte.
    3. Korrekte Generierung der Kaufsignale (Signal_x).
    """
    # Arrange
    inputs = simulation_data_input

    # Act
    result_df = prepare_simulation_dataframe(
        inputs["symbols"],
        inputs["prices_df"],
        inputs["start_date"],
        inputs["end_date"],
        inputs["config"]
    )

    # Assert
    # 1. Überprüfe die Spaltenstruktur und den Zeitbereich des resultierenden DataFrames
    expected_columns = ['ETF_A_Price', 'ETF_A_EMA_10', 'ETF_A_Signal_10', 'ETF_A_EMA_20', 'ETF_A_Signal_20']
    assert all(col in result_df.columns for col in expected_columns)
    assert result_df.index.min() == inputs["start_date"]
    assert result_df.index.max() == inputs["end_date"]

    # 2. Überprüfe die EMA-Berechnung (Stichprobe)
    # Manuelle Berechnung des EMA für den zweiten Tag (adjust=False)
    price_day1 = inputs["prices_df"]["ETF_A"].iloc[0]
    price_day2 = inputs["prices_df"]["ETF_A"].iloc[1]
    alpha_10 = 2 / (10 + 1) # Alpha für EMA_10
    expected_ema_10_day2 = (price_day2 * alpha_10) + (price_day1 * (1 - alpha_10))
    assert result_df["ETF_A_EMA_10"].iloc[1] == pytest.approx(expected_ema_10_day2)

    alpha_20 = 2 / (20 + 1) # Alpha für EMA_20
    expected_ema_20_day2 = (price_day2 * alpha_20) + (price_day1 * (1 - alpha_20))
    assert result_df["ETF_A_EMA_20"].iloc[1] == pytest.approx(expected_ema_20_day2)

    # 3. Überprüfe die Signalgenerierung
    # Am 21. Januar (Index 20) fällt der Preis stark. Das Signal wird an diesem Tag ausgelöst,
    # da der Preis unter den EMA fällt (crossover).
    assert result_df["ETF_A_Signal_10"].loc['2023-01-21'], "Das Kaufsignal (EMA_10) wurde am erwarteten Tag (21.01) nicht ausgelöst."
    assert not result_df["ETF_A_Signal_10"].loc['2023-01-20'], "Das Kaufsignal (EMA_10) wurde einen Tag zu früh (20.01) ausgelöst."
    assert not result_df["ETF_A_Signal_10"].loc['2023-01-22'], "Das Kaufsignal (EMA_10) wurde einen Tag zu spät (22.01) ausgelöst."
    
    # Testen Sie auch, dass das Signal für EMA_20 (längeres Fenster) eventuell anders reagiert oder auch ausgelöst wird.
    # Hier nehmen wir an, dass es auch für EMA_20 ausgelöst wird, da der Preissturz erheblich ist.
    assert result_df["ETF_A_Signal_20"].loc['2023-01-21'], "Das Kaufsignal (EMA_20) wurde am erwarteten Tag (21.01) nicht ausgelöst."


def test_select_etfs_by_sweep_line(sweep_line_input):
    """
    Testet den Sweep-Line-Algorithmus, um sicherzustellen, dass er die
    Gruppe von ETFs mit dem längsten gemeinsamen Handelszeitraum findet
    basierend auf den konfigurierten Volatilitätsbändern.
    """
    # Arrange
    ranking_df, prices_df, config = sweep_line_input

    # Act
    selected_symbols, start_date, end_date = select_etfs_by_sweep_line(config, ranking_df, prices_df)

    # Assert
    # Manuell berechnetes optimales Ergebnis:
    # Die längste Überlappung für 1 High und 1 Low ETF ist zwischen H1 (endet 31.12.2020) und L1 (endet 28.02.2021).
    # Der gemeinsame Zeitraum endet am 31.12.2020.
    # Start: max(H1_start, L1_start) = max(2020-01-01, 2020-02-01) = 2020-02-01.
    # Da das EMA-Fenster 10 ist, ist der früheste Start für die Simulation 9 Tage nach dem Startdatum der Daten.
    # EMA-Aufwärmzeit: 2020-02-01 + 9 Tage = 2020-02-10
    expected_start = pd.to_datetime('2020-02-10')
    expected_end = pd.to_datetime('2020-12-31')
    expected_symbols = ['H1', 'L1'] # Symbole der optimalen Gruppe

    assert sorted(selected_symbols) == sorted(expected_symbols)
    assert start_date == expected_start
    assert end_date == expected_end