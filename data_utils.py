import pandas as pd
import numpy as np
import csv
import requests
import json
from pathlib import Path
import logging

def fetch_etf_list(api_key, state='active'):
    """
    Ruft eine Liste von ETFs (aktiv oder delisted) von der Alpha Vantage API ab.
    Behandelt API-Fehler und konvertiert das CSV-Format der API-Antwort in eine Liste von Listen.
    """
    base_url = 'https://www.alphavantage.co/query'
    params = {
        'function': 'LISTING_STATUS',
        'state': state,
        'apikey': api_key
    }
    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status() # Löst HTTPError für schlechte Antworten (4xx oder 5xx) aus
        decoded_content = response.content.decode('utf-8')
        if "Error Message" in decoded_content or "Invalid API call" in decoded_content:
            logging.error(f"API Fehler beim Laden der ETF-Liste ({state}): {decoded_content.strip()}")
            raise Exception(f"API Fehler beim Laden der ETF-Liste ({state}): {decoded_content.strip()}")
        # Parsen der CSV-Antwort in eine Liste von Listen
        cr = csv.reader(decoded_content.splitlines(), delimiter=',')
        return list(cr)
    except requests.exceptions.RequestException as e:
        logging.error(f"Netzwerk- oder HTTP-Fehler beim Laden der ETF-Liste ({state}): {e}")
        raise Exception(f"Netzwerk- oder HTTP-Fehler beim Laden der ETF-Liste ({state}): {e}")
    except Exception as e:
        logging.error(f"Unerwarteter Fehler beim Laden der ETF-Liste ({state}): {e}")
        raise Exception(f"Unerwarteter Fehler beim Laden der ETF-Liste ({state}): {e}")

def filter_etfs_from_list(active_listing_data, inactive_listing_data, log_output_dir=None):
    """
    Filtert ETFs nach AssetType 'ETF' und Exchange 'NYSE ARCA' aus den Rohdatenlisten.
    Führt wichtige Datenintegritätsprüfungen durch (Duplikate, Datumslogik) und gibt detaillierte Statistiken aus.
    """
    logging.info("Starte ETF-Listenfilterung...")

    # Dictionary zum Speichern der Symbole, die aufgrund von Integritätsproblemen ausgeschlossen wurden
    excluded_by_integrity = {
        "duplicate_symbols": [],
        "active_with_delisting_date": [],
        "inactive_without_delisting_date": [],
        "delisted_before_ipo": []
    }

    # Konvertiert die Listen der API-Antworten in Pandas DataFrames
    header = active_listing_data[0]
    active_df = pd.DataFrame(active_listing_data[1:], columns=header)
    inactive_df = pd.DataFrame(inactive_listing_data[1:], columns=header)

    # Erstellt eine formatierte Zeichenkette für die Rohdaten-Statistik
    raw_summary_str = "\n--- ETF Listen-Zusammenfassung (Rohdaten) ---\n"
    raw_summary_str += f"Gesamte aktive Einträge in Rohdaten: {len(active_df)}\n"
    raw_summary_str += f"Gesamte inaktive Einträge in Rohdaten: {len(inactive_df)}\n"
    raw_summary_str += "\nAnzahl nach AssetType (Aktiv - Rohdaten):\n"
    for asset, count in active_df['assetType'].value_counts().items():
        raw_summary_str += f"  {asset}: {count}\n"
    raw_summary_str += "\nAnzahl nach Börse (Aktiv - Rohdaten):\n"
    for exch, count in active_df['exchange'].value_counts().items():
        raw_summary_str += f"  {exch}: {count}\n"
    raw_summary_str += "\nAnzahl nach AssetType (Inaktiv - Rohdaten):\n"
    for asset, count in inactive_df['assetType'].value_counts().items():
        raw_summary_str += f"  {asset}: {count}\n"
    raw_summary_str += "\nAnzahl nach Börse (Inaktiv - Rohdaten):\n"
    for exch, count in inactive_df['exchange'].value_counts().items():
        raw_summary_str += f"  {exch}: {count}\n"
    logging.info(raw_summary_str) # Gibt die gesamte Statistik als einen einzigen Log-Eintrag aus

    # Filtert nur Einträge vom AssetType 'ETF'
    active_etfs = active_df[active_df['assetType'] == 'ETF']
    inactive_etfs = inactive_df[inactive_df['assetType'] == 'ETF']
    
    # Erstellt eine formatierte Zeichenkette für die ETF-spezifische Statistik
    etf_only_summary_str = "\n--- ETF Listen-Zusammenfassung (Nur ETFs) ---\n"
    etf_only_summary_str += f"Gesamte aktive ETFs: {len(active_etfs)}\n"
    etf_only_summary_str += f"Gesamte inaktive ETFs: {len(inactive_etfs)}\n"
    etf_only_summary_str += "\nAnzahl nach Börse (Aktive ETFs):\n"
    for exch, count in active_etfs['exchange'].value_counts().items():
        etf_only_summary_str += f"  {exch}: {count}\n"
    etf_only_summary_str += "\nAnzahl nach Börse (Inaktive ETFs):\n"
    for exch, count in inactive_etfs['exchange'].value_counts().items():
        etf_only_summary_str += f"  {exch}: {count}\n"
    logging.info(etf_only_summary_str) # Gibt die gesamte Statistik als einen einzigen Log-Eintrag aus

    # Filtert weiter auf die Börse 'NYSE ARCA'
    filtered_active_etfs = active_etfs[active_etfs['exchange'] == 'NYSE ARCA'].copy()
    filtered_inactive_etfs = inactive_etfs[inactive_etfs['exchange'] == 'NYSE ARCA'].copy()

    logging.info("Führe Datenintegritäts-Checks durch...")

    # Konvertiert Datumsspalten in das Datetime-Format; ungültige Daten werden zu NaT (Not a Time)
    for df in [filtered_active_etfs, filtered_inactive_etfs]:
        df['ipoDate'] = pd.to_datetime(df['ipoDate'], format='%Y-%m-%d', errors='coerce')
        df['delistingDate'] = pd.to_datetime(df['delistingDate'], format='%Y-%m-%d', errors='coerce')

    # 1. Prüfung auf Duplikate in den Symbollisten (sowohl aktive als auch inaktive ETFs)
    all_symbols = pd.concat([filtered_active_etfs['symbol'], filtered_inactive_etfs['symbol']])
    duplicate_symbols = all_symbols[all_symbols.duplicated()].unique().tolist()
    if duplicate_symbols:
        excluded_by_integrity["duplicate_symbols"] = duplicate_symbols
        # Entfernt doppelte Symbole aus beiden DataFrames, um Eindeutigkeit zu gewährleisten
        filtered_active_etfs = filtered_active_etfs[~filtered_active_etfs['symbol'].isin(duplicate_symbols)]
        filtered_inactive_etfs = filtered_inactive_etfs[~filtered_inactive_etfs['symbol'].isin(duplicate_symbols)]

    # 2. Prüfung der Datumslogik: Aktive ETFs sollten kein Delisting-Datum haben (Consistency Check)
    active_with_delisting = filtered_active_etfs[filtered_active_etfs['delistingDate'].notna()]
    if not active_with_delisting.empty:
        excluded_by_integrity["active_with_delisting_date"] = active_with_delisting['symbol'].tolist()
        filtered_active_etfs = filtered_active_etfs[filtered_active_etfs['delistingDate'].isna()] # Entfernt diese ETFs

    # Inaktive ETFs sollten ein Delisting-Datum haben (Consistency Check)
    inactive_without_delisting = filtered_inactive_etfs[filtered_inactive_etfs['delistingDate'].isna()]
    if not inactive_without_delisting.empty:
        excluded_by_integrity["inactive_without_delisting_date"] = inactive_without_delisting['symbol'].tolist()
        filtered_inactive_etfs = filtered_inactive_etfs[filtered_inactive_etfs['delistingDate'].notna()] # Entfernt diese ETFs

    # 3. Prüfung: IPO-Datum muss vor Delisting-Datum liegen (verhindert "Time-Traveler"-Datenfehler)
    time_travelers = filtered_inactive_etfs[filtered_inactive_etfs['ipoDate'] > filtered_inactive_etfs['delistingDate']]
    if not time_travelers.empty:
       excluded_by_integrity["delisted_before_ipo"] = time_travelers['symbol'].tolist()
       filtered_inactive_etfs = filtered_inactive_etfs[filtered_inactive_etfs['ipoDate'] <= filtered_inactive_etfs['delistingDate']] # Entfernt diese ETFs

    # Schreibt die ausgeschlossenen Symbole in Log-Dateien, falls ein Output-Verzeichnis angegeben ist
    if log_output_dir:
        write_integrity_exclusion_files(excluded_by_integrity, log_output_dir)

    # Erstellt eine formatierte Zeichenkette für die finale Zusammenfassung der gefilterten ETFs
    filtered_summary_str = "\n--- ETF Listen-Zusammenfassung (Gefilterte NYSE ARCA ETFs) ---\n"
    filtered_summary_str += f"Gesamte aktive NYSE ARCA ETFs: {len(filtered_active_etfs)}\n"
    filtered_summary_str += f"Gesamte inaktive NYSE ARCA ETFs: {len(filtered_inactive_etfs)}\n"
    filtered_summary_str += "--- Ende Zusammenfassung ---\n"
    logging.info(filtered_summary_str) # Gibt die gesamte Zusammenfassung als einen einzigen Log-Eintrag aus

    logging.info(f"Gefiltert: {len(filtered_active_etfs)} aktive NYSE ARCA ETFs und {len(filtered_inactive_etfs)} inaktive.")
    return filtered_active_etfs, filtered_inactive_etfs

def write_integrity_exclusion_files(excluded_dict, output_dir):
    """
    Schreibt Log-Dateien für Symbole, die bei der Integritätsprüfung ausgeschlossen wurden.
    Dateien werden nach dem spezifischen Ausschlussgrund benannt und mit einem Schritt-Präfix versehen.
    """
    reason_map = {
        "duplicate_symbols": "Duplikate in aktiven/inaktiven Listen",
        "active_with_delisting_date": "Aktive ETFs mit Delisting-Datum",
        "inactive_without_delisting_date": "Inaktive ETFs ohne Delisting-Datum",
        "delisted_before_ipo": "ETFs mit Delisting-Datum vor IPO-Datum"
    }
    for reason_key, symbols in excluded_dict.items():
        if symbols:
            # Dateipfad mit "step1_" Präfix zur besseren Zuordnung zum Workflow-Schritt
            path = Path(output_dir) / f"step1_listing_integrity_{reason_key}.txt"
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"{len(symbols)} Symbole ausgeschlossen. Grund: {reason_map.get(reason_key, reason_key)}\n")
                for symbol in symbols:
                    f.write(f"{symbol}\n")
            logging.warning(f"{len(symbols)} Symbole wegen '{reason_map.get(reason_key, reason_key)}' ausgeschlossen. Details in {path}")

def fetch_daily_adjusted_data(symbol, outputsize, api_key):
    """
    Holt TIME_SERIES_DAILY_ADJUSTED Daten (historische Tagesschlusskurse) von der Alpha Vantage API für ein gegebenes Symbol.
    Behandelt API-Fehler und Ratenlimit-Hinweise.
    """
    base_url = "https://www.alphavantage.co/query?"
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        "outputsize": outputsize, # 'full' für die gesamte Historie, 'compact' für die letzten 100 Tage
        "apikey": api_key
    }
    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status() # Löst HTTPError für schlechte Antworten (4xx oder 5xx) aus
        data = response.json()
        return data
    except requests.exceptions.RequestException as e:
        logging.error(f"Fehler beim Abruf von Alpha Vantage TIME_SERIES_DAILY_ADJUSTED für {symbol}: {e}")
        return None
    except json.JSONDecodeError as e:
        logging.error(f"Fehler beim Decodieren der JSON-Antwort für {symbol}: {e}. Antwort: {response.text[:200]}...")
        return None

def process_etf_data(etf_list_path, api_key, limit=None, log_output_dir=None, list_type=None):
    """
    Verarbeitet ETF-Daten: Liest eine ETF-Liste ein, ruft historische Kursdaten für jeden ETF ab und speichert sie kombiniert.
    Behandelt fehlgeschlagene Abrufe und Ratenlimits.
    """
    logging.info(f"Starte Verarbeitung der ETF-Daten von: {etf_list_path}")
    try:
        etf_df = pd.read_csv(etf_list_path)
    except FileNotFoundError:
        logging.error(f"ETF-Liste nicht gefunden: {etf_list_path}")
        return pd.DataFrame() # Gibt leeren DataFrame zurück bei fehlender Datei

    etf_symbols = etf_df['symbol'].tolist()
    if limit: # Optionale Begrenzung der Anzahl der ETFs für Testzwecke oder Ratenlimit-Management
        logging.info(f"Limitiere die Verarbeitung auf die ersten {limit} ETFs.")
        etf_symbols = etf_symbols[:limit]

    all_prices_data = {} # Speichert die erfolgreich abgerufenen Preisdaten als Series
    failed_symbols = [] # Liste für Symbole, bei denen der Abruf fehlschlug
    total_etfs = len(etf_symbols)

    for i, symbol in enumerate(etf_symbols):
        logging.info(f"({i + 1}/{total_etfs}) Rufe Daten für {symbol} ab...")
        data = fetch_daily_adjusted_data(
            symbol=symbol, 
            outputsize="full", 
            api_key=api_key
        )
        # Prüft, ob gültige Zeitreihendaten in der API-Antwort vorhanden sind
        if data and "Time Series (Daily)" in data and data["Time Series (Daily)"]:
            prices = pd.DataFrame(data["Time Series (Daily)"]).T
            prices.index = pd.to_datetime(prices.index)
            # WICHTIG: Sortiert die Daten chronologisch aufsteigend, da die API sie umgekehrt (neuestes zuerst) liefert.
            prices = prices.sort_index(ascending=True)
            all_prices_data[symbol] = prices["5. adjusted close"].astype(float) # Speichert nur den angepassten Schlusskurs
        else:
            # Fehlerbehandlung und Logging bei fehlgeschlagenen API-Abrufen oder Ratenlimits
            if data and "Error Message" in data:
                logging.error(f"API Fehler für {symbol}: {data['Error Message']}")
            elif data and "Note" in data:
                logging.warning(f"API Ratenlimit-Hinweis für {symbol}: {data['Note']}")
            else:
                logging.warning(f"Fehler beim Abruf oder Parsen der Daten für {symbol}. Antwort: {data}")
            failed_symbols.append(symbol)

    if all_prices_data:
        combined_df = pd.DataFrame(all_prices_data)
        combined_df.index.name = "Date" # Benennt den Datumsindex
        logging.info(f"Daten für {len(all_prices_data)} ETFs erfolgreich verarbeitet.")
    else:
        combined_df = pd.DataFrame()
        logging.warning("Es konnten keine ETF-Kursdaten erfolgreich abgerufen werden.")

    # Schreibt eine Datei mit den Symbolen, deren Abruf fehlgeschlagen ist
    if failed_symbols and log_output_dir:
        write_failed_fetch_file(failed_symbols, total_etfs, len(all_prices_data), log_output_dir, list_type)

    logging.info(f"Abschluss der ETF-Datenverarbeitung für {etf_list_path}.")
    logging.info(f"ETF-Abruf-Statistik: {len(all_prices_data)} erfolgreich, {len(failed_symbols)} fehlgeschlagen, {total_etfs} insgesamt.")
    return combined_df

def save_csv_with_summary(df, path, description, config, columns_from_config=False):
    """
    Speichert einen DataFrame als CSV-Datei und gibt eine Zusammenfassung der gespeicherten Daten aus.
    Bietet die Option, spezifische Spalten basierend auf einer Konfiguration für die Ausgabe zu wählen.
    """
    headers = config['general'].get('etf_listing_output_header', None)

    if not df.empty:
        if columns_from_config and headers: # Speichert nur Spalten, die explizit im Header der Konfigurationsdatei definiert sind (z.B. für Listing-Dateien)
            df_to_save = df[headers]
            df_to_save.to_csv(path, index=False, encoding="utf-8-sig")
            logging.info(
                f"'{description}' erfolgreich gespeichert: {path} "
                f"({len(df_to_save)} Datenzeilen, {len(df_to_save.columns)} Spalten, "
                f"Headerzeile ohne Indexspalte)."
            )
        else: # Speichert alle Spalten des DataFrames
            if df.index.name:  # Wenn der Index einen Namen hat (z.B. bei Zeitreihendaten ist das Datum der Index)
                df.to_csv(path, index=True, encoding="utf-8-sig")
                logging.info(
                    f"'{description}' erfolgreich gespeichert: {path} "
                    f"({len(df)} Datenzeilen, {len(df.columns)} Spalten, Headerzeile mit Indexspalte ({df.index.name}))."
                )
            else:  # Wenn der Index keinen Namen hat (z.B. bei Rankings oder reinen Listen)
                df.to_csv(path, index=False, encoding="utf-8-sig")
                logging.info(
                    f"'{description}' erfolgreich gespeichert: {path} "
                    f"({len(df)} Datenzeilen, {len(df.columns)} Spalten, Headerzeile ohne Indexspalte)."
                )
    else:
        logging.warning(f"Keine Daten zum Speichern für '{description}' vorhanden. Datei '{path}' nicht erstellt.")

def load_combined_volatility_ranking(path):
    """
    Lädt das kombinierte Volatilitäts-Ranking aus einer CSV-Datei.
    Gibt einen leeren DataFrame zurück, wenn die Datei nicht gefunden wird oder ein Fehler auftritt.
    """
    try:
        df = pd.read_csv(path)
        logging.info(f"Volatilitätsranking geladen von: {path}")
        return df
    except FileNotFoundError:
        logging.error(f"Volatilitätsranking-Datei nicht gefunden: {path}")
        return pd.DataFrame() 
    except Exception as e:
        logging.error(f"Fehler beim Laden des Volatilitätsrankings von {path}: {e}")
        return pd.DataFrame()

def get_symbol_data_from_df(prices_df, symbol):
    """
    Extrahiert spezifische Preisdaten für ein gegebenes Symbol aus einem DataFrame.
    Gibt eine leere Series zurück, wenn das Symbol nicht gefunden wird.
    """
    if symbol in prices_df.columns:
        logging.info(f"Extrahiere Daten für Symbol: {symbol}")
        return prices_df[symbol].dropna()
    else:
        logging.warning(f"Symbol '{symbol}' nicht im DataFrame der Preisdaten gefunden.")
        return pd.Series(dtype='float64') 

def calculate_volatility_and_rank(price_data_df, config=None, trading_days_per_year=252, output_dir=None, list_type=None):
    """
    Berechnet die annualisierte Volatilität für jedes Symbol in einem DataFrame basierend auf täglichen Renditen.
    Wendet konfigurierbare Ausschlusskriterien an (z.B. NaN-Volatilität, 0-Volatilität, zu wenige Renditen) und erstellt ein Ranking.
    """
    logging.info("Starte Volatilitätsberechnung und Ranking.")

    if price_data_df.empty:
        logging.warning("Leerer DataFrame für Volatilitätsberechnung erhalten. Keine Berechnung durchgeführt.")
        return pd.DataFrame(columns=['Symbol', 'Volatilität', 'Anzahl_Renditen', 'Rang'])

    # Stellt sicher, dass der Index ein DatetimeIndex ist und die Daten chronologisch sortiert sind
    if not isinstance(price_data_df.index, pd.DatetimeIndex):
        price_data_df.index = pd.to_datetime(price_data_df.index)
    price_data_df = price_data_df.sort_index(ascending=True)

    # Konvertiert alle Spalten zu numerischen Werten; nicht-numerische werden zu NaN
    for col in price_data_df.columns:
        price_data_df[col] = pd.to_numeric(price_data_df[col], errors='coerce')

    # Berechnet tägliche Renditen und die annualisierte Volatilität (Standardabweichung der Renditen)
    daily_returns = price_data_df.pct_change(fill_method=None)
    num_valid_returns = daily_returns.count() # Anzahl der gültigen Renditen pro Symbol
    annualized_volatility = daily_returns.std() * np.sqrt(trading_days_per_year) # Annualisierung der Standardabweichung

    volatility_df = pd.DataFrame({
        'Symbol': annualized_volatility.index,
        'Volatilität': annualized_volatility.values,
        'Anzahl_Renditen': num_valid_returns.values
    })

    # Lädt konfigurierbare Ausschlusskriterien und Schwellenwerte
    exclusion_criteria = []
    min_returns_threshold = 252 # Standardwert: Anzahl der Handelstage in einem Jahr
    if config and 'volatility_calculation' in config:
        exclusion_criteria = config['volatility_calculation'].get('exclusion_criteria', [])
        min_returns_threshold = config['volatility_calculation'].get('min_returns_threshold', 252)

    # Dictionary zum Sammeln der Symbole, die aufgrund von Ausschlusskriterien entfernt werden
    excluded = {
        "nan_volatility": [],
        "zero_volatility": [],
        "too_few_returns": []
    }

    # Symbole mit NaN-Volatilität ausschließen (treten auf, wenn nicht genügend Preisdaten für die Berechnung vorhanden sind)
    if "nan_volatility" in exclusion_criteria:
        nan_volatility_symbols = volatility_df[volatility_df['Volatilität'].isna()]['Symbol'].tolist()
        if nan_volatility_symbols:
            logging.warning(f"Ausgeschlossene Symbole mit NaN-Volatilität (nicht genügend Daten): {', '.join(nan_volatility_symbols[:10])}{' ...' if len(nan_volatility_symbols)>10 else ''}")
            excluded["nan_volatility"].extend(nan_volatility_symbols)
            volatility_df = volatility_df.dropna(subset=['Volatilität'])

    # Symbole mit Volatilität <= 0 ausschließen (indiziert konstante Preise ohne Schwankung, was für Volatilitätsanalyse irrelevant ist)
    if "zero_volatility" in exclusion_criteria:
        zero_volatility_symbols = volatility_df[volatility_df['Volatilität'] <= 0]['Symbol'].tolist()
        if zero_volatility_symbols:
            logging.warning(f"Ausgeschlossene Symbole mit Volatilität <= 0 (konstante Preise): {', '.join(zero_volatility_symbols[:10])}{' ...' if len(zero_volatility_symbols)>10 else ''}")
            excluded["zero_volatility"].extend(zero_volatility_symbols)
            volatility_df = volatility_df[volatility_df['Volatilität'] > 0]

    # Symbole mit zu wenigen Renditen ausschließen (nicht genügend historische Daten für eine statistisch sinnvolle Volatilität)
    if "too_few_returns" in exclusion_criteria:
        low_returns_symbols = volatility_df[volatility_df['Anzahl_Renditen'] < min_returns_threshold]['Symbol'].tolist()
        if low_returns_symbols:
            logging.warning(f"Ausgeschlossene Symbole mit weniger als {min_returns_threshold} Renditen: {', '.join(low_returns_symbols[:10])}{' ...' if len(low_returns_symbols)>10 else ''}")
            excluded["too_few_returns"].extend(low_returns_symbols)
            volatility_df = volatility_df[volatility_df['Anzahl_Renditen'] >= min_returns_threshold]

    # Sortiert die verbleibenden ETFs nach Volatilität in absteigender Reihenfolge und weist Ränge zu
    volatility_df = volatility_df.sort_values(by='Volatilität', ascending=False).reset_index(drop=True)
    volatility_df['Rang'] = volatility_df.index + 1

    # Schreibt die ausgeschlossenen Symbole in separate Log-Dateien
    if output_dir:
        write_exclusion_file(excluded, output_dir, list_type)
        
    total_excluded = sum(len(s) for s in excluded.values())
    logging.info(f"Volatilitätsberechnung abgeschlossen. {len(volatility_df)} ETFs im Ranking.")
    if total_excluded:
        logging.info(f"Insgesamt wurden {total_excluded} Symbole aufgrund von Datenqualitätsproblemen ausgeschlossen (Typ: {list_type if list_type else 'Unbekannt'}).")

    return volatility_df

def select_etfs_by_sweep_line(config, ranking_df, etf_prices_df):
    """
    Wählt die beste Gruppe von ETFs über verschiedene Volatilitätsbänder hinweg aus,
    um den längsten gemeinsamen Handelszeitraum zu maximieren.
    Verwendet einen Sweep-Line-Algorithmus zur effizienten Periodenfindung.
    """
    import heapq
    from datetime import datetime

    logging.info("Starte ETF-Auswahl mit Sweep-Line-Algorithmus...")

    # Liest die gewünschte Anzahl von ETFs pro Volatilitätsband (hoch, mittel, niedrig) aus der Konfiguration
    bands_config = config['simulation'].get('selection_volatility_bands', {})
    n_high = bands_config.get('high', 0)
    n_low = bands_config.get('low', 0)
    n_medium = bands_config.get('medium', 0)

    max_ema_window = max(config['simulation']['ema_windows']) # Ermittelt das größte EMA-Fenster für die Mindestdatenprüfung
    config_start_date = pd.to_datetime(config['simulation']['start_date'])
    config_end_date = pd.to_datetime(config['simulation']['end_date'])

    # 1. Definiert Kandidatenpools basierend auf dem Volatilitäts-Ranking.
    # Das Ranking wird in drei Drittel (hoch, mittel, niedrig) unterteilt.
    num_etfs = len(ranking_df)
    
    # Robuste Aufteilung, auch bei sehr wenigen ETFs im Ranking
    if num_etfs < 3:
        logging.warning("Zu wenige ETFs im Ranking, um drei Volatilitätsbänder zu bilden. Auswahl wird möglicherweise ungenau.")
        high_pool_df = ranking_df
        medium_pool_df = pd.DataFrame()
        low_pool_df = pd.DataFrame()
    else:
        third = num_etfs // 3
        high_pool_df = ranking_df.iloc[:third]
        medium_pool_df = ranking_df.iloc[third : 2 * third]
        low_pool_df = ranking_df.iloc[2 * third:]

    # Wählt eine größere Anzahl von Top-/Bottom-Kandidaten aus jedem Pool für die Sweep-Line-Analyse,
    # um eine bessere Chance auf überlappende historische Datenzeiträume zu haben.
    high_candidates_symbols = high_pool_df.head(min(len(high_pool_df), 100))['Symbol'].tolist()
    low_candidates_symbols = low_pool_df.tail(min(len(low_pool_df), 100))['Symbol'].tolist()
    
    # Wählt Kandidaten aus der Mitte des mittleren Drittels
    mid_candidates_symbols = []
    if not medium_pool_df.empty:
        medium_center_index = len(medium_pool_df) // 2
        medium_pool_start = max(0, medium_center_index - min(medium_center_index, 50)) # Bis zu 50 ETFs vor der Mitte
        medium_pool_end = medium_center_index + min(len(medium_pool_df) - medium_center_index, 50) # Bis zu 50 ETFs nach der Mitte
        mid_candidates_symbols = medium_pool_df.iloc[medium_pool_start:medium_pool_end]['Symbol'].tolist()


    # 2. Extrahiert Start- und Enddaten für alle relevanten Kandidaten-ETFs.
    # Berücksichtigt dabei die Mindestanforderungen für EMA-Berechnungen und konfigurierte Start/Enddaten.
    all_candidates = []
    for symbol_list, category in [(high_candidates_symbols, 'high'), (low_candidates_symbols, 'low'), (mid_candidates_symbols, 'mid')]:
        for symbol in symbol_list:
            if symbol in etf_prices_df.columns:
                prices = etf_prices_df[symbol].dropna()
                # Stellt sicher, dass genügend Daten für die größte EMA-Periode verfügbar sind (für die Aufwärmphase)
                if len(prices) >= max_ema_window:
                    earliest_sim_start = prices.index[max_ema_window - 1] # Frühestes mögliches Startdatum für Simulation nach EMA-Aufwärmphase
                    start_date = max(config_start_date, earliest_sim_start) # Nimmt das spätere von Konfigurations- oder EMA-Startdatum
                    end_date = min(config_end_date, prices.index[-1]) # Nimmt das frühere von Konfigurations- oder letztem verfügbaren Datenpunkt
                    if start_date < end_date: # Der Zeitraum muss gültig sein (Start muss vor Ende liegen)
                        all_candidates.append({'end': end_date, 'start': start_date, 'symbol': symbol, 'category': category})
                else:
                    logging.debug(f"ETF {symbol} hat nicht genügend Daten ({len(prices)} Punkte) für EMA-Fenster {max_ema_window}. Ausgeschlossen von der Sweep-Line-Analyse.")

    # 3. Implementierung des Sweep-Line Algorithmus.
    # Die Kandidaten werden nach ihrem Enddatum in absteigender Reihenfolge sortiert.
    all_candidates.sort(key=lambda x: x['end'], reverse=True)

    high_heap, low_heap, mid_heap = [], [], [] # Min-Heaps zur effizienten Verfolgung der frühesten Startdaten pro Kategorie
    best_interval_len = -1 # Länge des besten gefundenen gemeinsamen Zeitraums in Tagen
    best_group_info = None # Speichert die Symbole und den gemeinsamen Zeitraum der besten Gruppe

    for candidate in all_candidates:
        e, s, sym, cat = candidate['end'], candidate['start'], candidate['symbol'], candidate['category']
        
        # Fügt den Kandidaten zum entsprechenden Heap hinzu (geordnet nach Startdatum, frühestes zuerst)
        if cat == 'high': heapq.heappush(high_heap, (s, sym))
        elif cat == 'low': heapq.heappush(low_heap, (s, sym))
        elif cat == 'mid': heapq.heappush(mid_heap, (s, sym))
        
        # Prüft, ob genügend ETFs in allen benötigten Kategorien (high, low, medium) im aktuellen "Sweep-Fenster" vorhanden sind
        if len(high_heap) >= n_high and len(low_heap) >= n_low and len(mid_heap) >= n_medium:
            # Extrahiert die "n_X" ETFs mit den frühesten Startdaten aus jedem Heap
            high_early = heapq.nsmallest(n_high, high_heap) if n_high > 0 else []
            low_early = heapq.nsmallest(n_low, low_heap) if n_low > 0 else []
            mid_early = heapq.nsmallest(n_medium, mid_heap) if n_medium > 0 else []

            group_starts = []
            if n_high > 0 and high_early:
                group_starts.append(max(item[0] for item in high_early)) # Spätestes Startdatum innerhalb der High-Vola-Gruppe
            if n_low > 0 and low_early:
                group_starts.append(max(item[0] for item in low_early)) # Spätestes Startdatum innerhalb der Low-Vola-Gruppe
            if n_medium > 0 and mid_early:
                group_starts.append(max(item[0] for item in mid_early)) # Spätestes Startdatum innerhalb der Medium-Vola-Gruppe
                
            if not group_starts: 
                continue

            group_start = max(group_starts) # Das späteste Startdatum unter allen ausgewählten ETFs in der aktuellen Gruppe
            
            if e > group_start: # Wenn das aktuelle Enddatum nach dem spätesten Startdatum der Gruppe liegt, ist der Zeitraum gültig
                interval_length = (e - group_start).days # Berechnet die Länge des gemeinsamen Zeitraums in Tagen
                if interval_length > best_interval_len: # Wenn der aktuelle Zeitraum der beste bisher gefundene ist
                    best_interval_len = interval_length
                    # Sammelt die Symbole der aktuell besten Gruppe
                    final_selection = []
                    if n_high > 0: final_selection.extend([s for _, s in high_early])
                    if n_low > 0: final_selection.extend([s for _, s in low_early])
                    if n_medium > 0: final_selection.extend([s for _, s in mid_early])
                    
                    best_group_info = (final_selection, group_start, e)

    if not best_group_info:
        logging.error("Konnte mit dem Sweep-Line-Algorithmus keine passende ETF-Gruppe finden, die den Konfigurationskriterien entspricht.")
        return [], None, None

    final_selection, final_start, final_end = best_group_info
    logging.info(f"Beste gefundene Gruppe mit Sweep-Line: {len(final_selection)} ETFs für {best_interval_len} Tage.")
    return final_selection, final_start, final_end

def select_etf_symbols(config: dict, ranking_df: pd.DataFrame, etf_prices_df: pd.DataFrame) -> tuple:
    """
    Wählt die Liste der zu simulierenden ETF-Symbole basierend auf der konfigurierten Auswahlmethode (z.B. Volatilitätsbänder)
    und bestimmt den größten gemeinsamen Simulationszeitraum für diese.
    """
    selection_method = config['simulation'].get('selection_method')

    if selection_method == 'volatility_bands':
        # Verwendet den Sweep-Line-Algorithmus zur Auswahl der ETFs und Bestimmung des Zeitraums
        final_selection, final_start_date, final_end_date = select_etfs_by_sweep_line(config, ranking_df, etf_prices_df)
    else:
        logging.error(f"Unbekannte 'selection_method': {selection_method}. Bitte 'volatility_bands' in config.json verwenden.")
        return [], None, None

    if not final_selection:
        logging.error("Es konnte keine passende Gruppe von ETFs mit einem gemeinsamen Handelszeitraum gefunden werden.")
        return [], None, None

    logging.info(f"--- Final ausgewählte ETFs für Simulation ({len(final_selection)}) ---")

    # Erstellt einen DataFrame für die detaillierte Anzeige der ausgewählten ETFs inkl. zugeordnetem Volatilitätsband
    band_map = {}
    num_etfs = len(ranking_df)
    if num_etfs > 0:
        third = num_etfs // 3
        for i, row in ranking_df.iterrows():
            if i < third:
                band_map[row['Symbol']] = 'Hoch'
            elif i < 2 * third:
                band_map[row['Symbol']] = 'Mittel'
            else:
                band_map[row['Symbol']] = 'Niedrig'

    selected_etfs_details = []
    for symbol in final_selection:
        rank_info = ranking_df[ranking_df['Symbol'] == symbol]
        if not rank_info.empty:
            status = rank_info['Status'].iloc[0] if 'Status' in rank_info.columns else 'N/A'
            rank = rank_info['Rang'].iloc[0]
            volatility = rank_info['Volatilität'].iloc[0]
            band = band_map.get(symbol, 'N/A')
            selected_etfs_details.append({'Symbol': symbol, 'Band': band, 'Status': status, 'Rang': rank, 'Volatilität': volatility})
    
    if selected_etfs_details:
        details_df = pd.DataFrame(selected_etfs_details).sort_values(by='Rang')
        display_columns = ['Symbol', 'Band', 'Status', 'Rang', 'Volatilität']
        details_df = details_df[display_columns]
        logging.info("\n" + details_df.to_string(index=False)) # Gibt den detaillierten DataFrame ins Log aus
    logging.info(f"Finaler gemeinsamer Simulationszeitraum: {final_start_date.date()} bis {final_end_date.date()}")
    
    return final_selection, final_start_date, final_end_date

def prepare_simulation_dataframe(symbols, prices_df, start_date, end_date, config):
    """
    Erstellt den finalen DataFrame für die Simulation.
    Dieser DataFrame enthält für jeden ETF den bereinigten Preis, alle berechneten EMAs und die Kaufsignale.
    """
    logging.info("Erstelle den finalen DataFrame für die Simulation...")
    
    all_etf_data = {} # Dictionary zum Sammeln der individuellen ETF-DataFrames
    ema_windows = config['simulation']['ema_windows'] # Konfigurierte EMA-Fenstergrößen

    for symbol in symbols:
        # Verwendet die volle Historie der Preise für die EMA-Berechnung, um einen "Anlauf-Bias" zu vermeiden.
        full_prices = prices_df[symbol].dropna()
        
        # Filtert die Preise dann auf den gemeinsamen Simulationszeitraum
        sim_prices = full_prices.loc[start_date:end_date]
        
        if sim_prices.empty:
            logging.warning(f"Keine Preisdaten für {symbol} im Simulationszeitraum ({start_date.date()} - {end_date.date()}). Überspringe ETF.")
            continue

        etf_df = pd.DataFrame({'Price': sim_prices}) # Basis-DataFrame für den aktuellen ETF
        
        for window in ema_windows:
            # Berechnet EMA auf der vollen Historie und filtert dann auf den Simulationszeitraum
            full_ema = full_prices.ewm(span=window, adjust=False).mean()
            sim_ema = full_ema.loc[start_date:end_date]
            etf_df[f'EMA_{window}'] = sim_ema
            
            # Berechnet das Kaufsignal: Preis kreuzt EMA von oben nach unten
            price_prev = etf_df['Price'].shift(1)
            ema_prev = etf_df[f'EMA_{window}'].shift(1)
            etf_df[f'Signal_{window}'] = (price_prev > ema_prev) & (etf_df['Price'] < etf_df[f'EMA_{window}'])
            etf_df[f'Signal_{window}'] = etf_df[f'Signal_{window}'].fillna(False) # Ersetzt NaN-Werte (z.B. am Anfang der Serie) durch False

        all_etf_data[symbol] = etf_df

    if not all_etf_data:
        logging.warning("Keine ETFs mit ausreichenden Daten für die Simulation gefunden. Der Simulations-DataFrame ist leer.")
        return pd.DataFrame()

    # Kombiniert alle individuellen ETF-DataFrames zu einem einzigen, großen DataFrame
    final_df = pd.concat(all_etf_data, axis=1)

    # Wandelt den Spalten-Multi-Index (Symbol, Metrik) in einen flachen Index um (z.B. 'GSC_Price') für die CSV-Speicherung
    final_df.columns = ['_'.join(col).strip() for col in final_df.columns.values]
    return final_df

def write_exclusion_file(excluded_dict, output_dir, list_type=None): # list_type hinzugefügt
    """
    Schreibt Log-Dateien für Symbole, die aufgrund von Volatilitäts-Ausschlusskriterien entfernt wurden.
    Dateien sind nach dem Grund des Ausschlusses benannt und mit einem Schritt-Präfix versehen.
    Zusätzlich wird ein list_type (z.B. 'active'/'inactive') in den Dateinamen aufgenommen.
    """
    reason_map = {
        "nan_volatility": "NaN-Volatilität (nicht genügend Daten)",
        "zero_volatility": "Volatilität <= 0 (konstante Preise)",
        "too_few_returns": "Zu wenige Renditen"
    }
    for reason_key, symbols in excluded_dict.items():
        if symbols:
            # Füge list_type zum Dateinamen hinzu, wenn vorhanden
            type_suffix = f"_{list_type}" if list_type else ""
            path = Path(output_dir) / f"step3_volatility_exclusion_{reason_key}{type_suffix}.txt"
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"{len(symbols)} Symbole ausgeschlossen. Grund: {reason_map.get(reason_key, reason_key)}\n")
                for symbol in symbols:
                    f.write(f"{symbol}\n")
            logging.info(f"{len(symbols)} Symbole wegen '{reason_map.get(reason_key, reason_key)}' ausgeschlossen (Typ: {list_type if list_type else 'Unbekannt'}). Liste gespeichert unter {path}")

def write_failed_fetch_file(failed_symbols, total, success, output_dir, list_type):
    """
    Schreibt eine Log-Datei für ETFs, deren API-Abruf für Kursdaten fehlgeschlagen ist.
    Der Dateiname ist spezifisch für aktive oder inaktive Listen und mit einem Schritt-Präfix versehen.
    """
    if not failed_symbols:
        return
    type_str = list_type if list_type else "unknown" # Sicherstellt einen gültigen Typ für den Dateinamen
    # Dateipfad mit "step2_" Präfix zur besseren Zuordnung zum Workflow-Schritt
    path = Path(output_dir) / f"step2_price_fetch_failed_{type_str}_symbols.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Gesamt ETFs: {total}\n")
        f.write(f"Fehlgeschlagen: {len(failed_symbols)}\n")
        f.write(f"Erfolgreich: {success}\n")
        f.write("Fehlgeschlagene Symbole:\n")
        for symbol in failed_symbols:
            f.write(f"{symbol}\n")
    logging.info(f"{len(failed_symbols)} Symbole konnten nicht geladen werden für '{type_str}'. Liste gespeichert unter {path}")