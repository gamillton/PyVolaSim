import os
import pandas as pd
import argparse
from dotenv import load_dotenv
import json
import sys
from pathlib import Path
import logging
import shutil

# Import der Hilfsfunktionen aus den anderen Modulen
from data_utils import (
    fetch_etf_list,
    filter_etfs_from_list,
    save_csv_with_summary,
    calculate_volatility_and_rank,
    process_etf_data,
    select_etf_symbols,
    prepare_simulation_dataframe
)
from trading_strategies import simulate_dca_strategy, simulate_ema_accumulation_strategy
from analysis_and_viz import calculate_performance_metrics, plot_strategy_comparison, plot_group_bar_charts, plot_forensic_analysis

def get_api_key():
    """Lädt den API-Schlüssel aus der .env-Datei."""
    load_dotenv()
    api_key = os.getenv("API_KEY")
    if not api_key:
        logging.error("API Key nicht gefunden. Bitte stellen Sie sicher, dass er in der .env Datei definiert ist.")
        raise Exception("API Key nicht gefunden. Bitte stellen Sie sicher, dass er in der .env Datei definiert ist.")
    return api_key

def load_config(config_path='config.json'):
    """Lädt die Konfigurationsparameter aus einer JSON-Datei."""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        return config
    except FileNotFoundError:
        logging.error(f"Fehler: Konfigurationsdatei '{config_path}' nicht gefunden. Bitte erstellen Sie sie.")
        sys.exit(1)
    except json.JSONDecodeError:
        logging.error(f"Fehler: Konfigurationsdatei '{config_path}' ist kein gültiges JSON. Bitte überprüfen Sie die Syntax.")
        sys.exit(1)

def setup_logging(log_file='app.log'):
    """Richtet das Logging-System ein, um Nachrichten in eine Datei und auf die Konsole zu schreiben."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file), # Loggt in eine Datei
            logging.StreamHandler(sys.stdout) # Loggt auf die Konsole
        ]
    )

def clear_directory(directory_path: Path):
    """Löscht alle Dateien und Unterverzeichnisse in einem angegebenen Verzeichnis."""
    if directory_path.exists() and directory_path.is_dir():
        for item in directory_path.iterdir():
            if item.is_file():
                item.unlink()  # Datei löschen
            elif item.is_dir():
                shutil.rmtree(item)  # Unterverzeichnis rekursiv löschen
        logging.info(f"Inhalt des Verzeichnisses '{directory_path}' wurde geleert.")
    else:
        logging.warning(f"Verzeichnis '{directory_path}' existiert nicht oder ist keine Ordner. Überspringe das Leeren.")

def main():
    # Argument-Parser für Kommandozeilen-Optionen
    parser = argparse.ArgumentParser(description='Verwaltet und analysiert ETF-Daten und Anlagestrategien.')
    parser.add_argument('--config', type=str, default='config.json', help='Pfad zur Konfigurationsdatei.')

    # Definition der einzelnen Schritte des Workflows als Kommandozeilen-Argumente
    parser.add_argument('--step1-fetch-filter-lists', action='store_true', help='Ruft die aktiven und inaktiven ETF-Listen ab und filtert sie nach Kriterien (NYSE ARCA, ETF-Typ).')
    parser.add_argument('--step2-process-etfs', type=str, choices=['active', 'inactive', 'all'], help='Verarbeitet historische Kursdaten für ausgewählte ETFs (aktiv, inaktiv oder alle). Führt API-Abrufe durch.')
    parser.add_argument('--step3-calculate-volatility', action='store_true', help='Berechnet die annualisierte Volatilität und erstellt ein Ranking der ETFs. Schließt ungeeignete ETFs aus.')
    parser.add_argument('--step4-prepare-simulation-data', action='store_true', help='Wählt ETFs für die Simulation basierend auf Volatilitätsbändern aus und bereitet deren Daten vor (inkl. EMA und Kaufsignale).')
    parser.add_argument('--step5-run-simulation', action='store_true', help='Führt Anlagestrategie-Simulationen (Dollar-Cost Averaging, EMA-basierte Akkumulation) durch und speichert die Ergebnisse.')
    parser.add_argument('--step6-generate-plots', action='store_true', help='Erstellt visuelle Darstellungen der Simulationsergebnisse (Performance-Vergleiche, Balkendiagramme, forensische Plots).')

    # Optionales Argument zur Limitierung der ETF-Anzahl für Testläufe
    parser.add_argument('--limit', type=int, default=None, help='Limitiert die Anzahl der zu verarbeitenden ETFs (überschreibt Konfiguration). Nützlich für schnelle Testläufe.')

    args = parser.parse_args()
    config = load_config(args.config)

    # Logik zum Überschreiben von Konfigurationswerten durch Kommandozeilen-Argumente
    # Wenn ein Schritt über die Kommandozeile explizit angefordert wird, wird die entsprechende Konfigurationsoption auf True gesetzt.
    if args.step1_fetch_filter_lists:
        config['data_fetching']['fetch_listing'] = True 
    if args.step2_process_etfs:
        config['data_fetching']['process_active_etfs'] = (args.step2_process_etfs in ['active', 'all'])
        config['data_fetching']['process_inactive_etfs'] = (args.step2_process_etfs in ['inactive', 'all'])
    if args.step3_calculate_volatility:
        config['volatility_calculation']['calculate'] = True
    if args.limit: config['data_fetching']['limit_etf_symbols'] = args.limit

    api_key = get_api_key()

    # Erstellen der Ausgabeverzeichnisse, falls sie noch nicht existieren
    data_dir = Path(config['general']['data_output_dir'])
    log_dir = Path(config['general']['log_output_dir'])
    plots_dir = Path(config['general']['plots_output_dir'])
    data_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_dir / 'app.log') # Logging initialisieren
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Zentrale Definition der Pfade zu allen Daten- und Ergebnisdateien
 
    # Schritt 1
    active_etf_list_path = data_dir / config['general']['active_etf_list_filename']
    inactive_etf_list_path = data_dir / config['general']['inactive_etf_list_filename']
    
    # Schritt 2
    active_etf_prices_path = data_dir / config['general']['active_etf_prices_filename']
    inactive_etf_prices_path = data_dir / config['general']['inactive_etf_prices_filename']    
    
    # Schritt 3
    combined_volatility_ranking_path = data_dir / config['general']['combined_volatility_ranking_filename']
    active_volatility_ranking_path = data_dir / config['general']['active_volatility_ranking_filename']
    inactive_volatility_ranking_path = data_dir / config['general']['inactive_volatility_ranking_filename']
    
    # Schritt 4
    simulation_data_path = data_dir / config['general']['simulation_data_filename']

    # Schritt 5
    dca_results_path = data_dir / config['general']['dca_results_filename']
    ema_results_path = data_dir / config['general']['ema_results_filename']
    performance_summary_path = data_dir / config['general']['performance_summary_filename']

    # --- SCHRITT 1: Abruf und Filterung der ETF-Listen ---
    # Führt den Abruf von ETF-Listen von der API durch und filtert sie nach Asset-Typ und Börse.
    if args.step1_fetch_filter_lists or config['data_fetching'].get('fetch_listing', False):
        logging.info("--- SCHRITT 1: Starte Abruf und Filterung der ETF-Listen ---")
        try:
            logging.info("Lade aktive ETFs von der Alpha Vantage API...")
            active_data_raw = fetch_etf_list(api_key, state='active')
            logging.info("Lade inaktive ETFs von der Alpha Vantage API...")
            inactive_data_raw = fetch_etf_list(api_key, state='delisted')

            # Filtert die Rohdaten und führt Integritätsprüfungen durch
            filtered_active_etfs_df, filtered_inactive_etfs_df = filter_etfs_from_list(
                active_data_raw, inactive_data_raw, log_output_dir=log_dir
            )

            # Speichert die gefilterten Listen in CSV-Dateien
            save_csv_with_summary(filtered_active_etfs_df, active_etf_list_path, "Aktive ETFs", config, columns_from_config=True)
            save_csv_with_summary(filtered_inactive_etfs_df, inactive_etf_list_path, "Inaktive ETFs", config, columns_from_config=True)

        except Exception as e:
            logging.exception(f"Fehler beim Abruf der ETF-Listen: {e}")
        logging.info("--- SCHRITT 1: Abruf und Filterung der ETF-Listen abgeschlossen. ---")

    # --- SCHRITT 2: Verarbeitung der historischen Preisdaten ---
    # Ruft historische Tageskursdaten für die gefilterten ETFs ab und speichert sie.
    if args.step2_process_etfs or config['data_fetching'].get('process_active_etfs', False) or config['data_fetching'].get('process_inactive_etfs', False):
        logging.info("--- SCHRITT 2: Starte Verarbeitung historischer Preisdaten ---")

        if config['data_fetching'].get('process_active_etfs', False):
            logging.info("Verarbeite aktive NYSE ARCA ETFs...")
            try:
                if not active_etf_list_path.exists():
                    logging.warning(f"Fehler: ETF-Liste für aktive ETFs '{active_etf_list_path}' nicht gefunden. Bitte zuerst Schritt 1 ausführen.")
                else:
                    nyse_arca_df_active = process_etf_data(
                        active_etf_list_path, api_key, config['data_fetching'].get('limit_etf_symbols'), log_output_dir=log_dir, list_type='active'
                    )
                    
                    if not nyse_arca_df_active.empty:
                        save_csv_with_summary(nyse_arca_df_active, active_etf_prices_path, "Aktive NYSE ARCA ETF-Kursdaten", config)
                    else:
                        logging.warning("Keine aktiven NYSE ARCA ETF-Kursdaten zum Speichern vorhanden.")

            except Exception as e:
                logging.exception(f"Fehler beim Verarbeiten aktiver ETFs: {e}")
            logging.info("Ende Verarbeitung aktiver NYSE ARCA ETFs.")

        if config['data_fetching'].get('process_inactive_etfs', False):
            logging.info("Verarbeite inaktive NYSE ARCA ETFs...")
            try:
                if not inactive_etf_list_path.exists():
                    logging.warning(f"Fehler: ETF-Liste für inaktive ETFs '{inactive_etf_list_path}' nicht gefunden. Bitte zuerst Schritt 1 ausführen.")
                else:
                    nyse_arca_df_inactive = process_etf_data(
                        inactive_etf_list_path, api_key, config['data_fetching'].get('limit_etf_symbols'), log_output_dir=log_dir, list_type='inactive'
                    )
                    
                    if not nyse_arca_df_inactive.empty:
                        save_csv_with_summary(nyse_arca_df_inactive, inactive_etf_prices_path, "Inaktive NYSE ARCA ETF-Kursdaten", config)
                    else:
                        logging.warning("Keine inaktiven NYSE ARCA ETF-Kursdaten zum Speichern vorhanden.")

            except Exception as e:
                logging.exception(f"Fehler beim Verarbeiten inaktiver ETFs: {e}")
            logging.info("Ende Verarbeitung inaktiver NYSE ARCA ETFs.")
        logging.info("--- SCHRITT 2: Verarbeitung historischer Preisdaten abgeschlossen. ---")


    # --- SCHRITT 3: Volatilitätsberechnung und Ranking ---
    # Berechnet die annualisierte Volatilität der ETFs und erstellt ein Ranking.
    if args.step3_calculate_volatility or config['volatility_calculation'].get('calculate', False):
        logging.info("--- SCHRITT 3: Starte Volatilitätsberechnung und Ranking ---")
        all_volatility_rankings = []

        # Verarbeitung aktiver ETFs
        if active_etf_prices_path.exists():
            df_active_data = pd.read_csv(active_etf_prices_path, index_col=0, parse_dates=True)
            # Übergibt 'active' als list_type, um separate Log-Dateien für Ausschlüsse zu erstellen
            active_vol_ranking = calculate_volatility_and_rank(df_active_data, config, output_dir=log_dir, list_type='active')
            
            # Fügt das aktive Ranking hinzu, falls es Daten enthält
            if not active_vol_ranking.empty:
                active_vol_ranking['Status'] = 'active'
                all_volatility_rankings.append(active_vol_ranking)
                save_csv_with_summary(active_vol_ranking, active_volatility_ranking_path, "Aktives Volatilitäts-Ranking", config)
            else:
                logging.warning(f"Keine aktiven ETFs nach Volatilitätsberechnung und Filterung übrig. '{active_volatility_ranking_path}' wird nicht erstellt.")
        else:
            logging.warning(f"'{active_etf_prices_path}' nicht gefunden. Überspringe Volatilitätsberechnung für aktive ETFs.")

        # Verarbeitung inaktiver ETFs
        if inactive_etf_prices_path.exists():
            df_inactive_data = pd.read_csv(inactive_etf_prices_path, index_col=0, parse_dates=True)
            # Übergibt 'inactive' als list_type, um separate Log-Dateien für Ausschlüsse zu erstellen
            inactive_vol_ranking = calculate_volatility_and_rank(df_inactive_data, config, output_dir=log_dir, list_type='inactive')
            
            # Fügt das inaktive Ranking hinzu, falls es Daten enthält
            if not inactive_vol_ranking.empty:
                inactive_vol_ranking['Status'] = 'inactive'
                all_volatility_rankings.append(inactive_vol_ranking)
                save_csv_with_summary(inactive_vol_ranking, inactive_volatility_ranking_path, "Inaktives Volatilitäts-Ranking", config)
            else:
                logging.warning(f"Keine inaktiven ETFs nach Volatilitätsberechnung und Filterung übrig. '{inactive_volatility_ranking_path}' wird nicht erstellt.")
        else:
            logging.warning(f"'{inactive_etf_prices_path}' nicht gefunden. Überspringe Volatilitätsberechnung für inaktive ETFs.")

        # Erstellt ein kombiniertes Volatilitäts-Ranking, falls beide Listen vorhanden sind
        if len(all_volatility_rankings) == 2: # Prüft, ob Rankings für aktive und inaktive ETFs erstellt wurden
            logging.info("Erstelle kombiniertes Volatilitäts-Ranking...")
            combined_vol_ranking = pd.concat(all_volatility_rankings, ignore_index=True)
            combined_vol_ranking = combined_vol_ranking.sort_values(by='Volatilität', ascending=False).reset_index(drop=True)
            combined_vol_ranking['Rang'] = combined_vol_ranking.index + 1
            final_cols = ['Symbol', 'Status', 'Volatilität', 'Anzahl_Renditen', 'Rang']
            combined_vol_ranking = combined_vol_ranking[final_cols]
            save_csv_with_summary(combined_vol_ranking, combined_volatility_ranking_path, "Kombiniertes Volatilitäts-Ranking", config)
            logging.info(f"Kombiniertes Volatilitäts-Ranking erfolgreich in '{combined_volatility_ranking_path}' gespeichert.")
        elif len(all_volatility_rankings) == 1:
            logging.warning("Nur ein Ranking (aktiv oder inaktiv) konnte erfolgreich erstellt werden. Kein kombiniertes Ranking erstellt, aber individuelles Ranking ist verfügbar.")
        else:
            logging.warning("Keine ETFs verarbeitet oder keine gültigen Rankings erstellt. Kein kombiniertes Ranking erstellt.")
            
        logging.info("--- SCHRITT 3: Volatilitätsberechnung und Ranking abgeschlossen. ---")

    # --- SCHRITT 4: Datenvorbereitung für Simulation ---
    # Wählt die ETFs für die Simulation aus und bereitet alle benötigten Daten vor (Kurse, EMAs, Signale).
    if args.step4_prepare_simulation_data:
        logging.info("--- SCHRITT 4: Starte Datenvorbereitung für Simulation ---")
        logging.info("Lade Preisdaten für aktive und inaktive ETFs...")
        df_active = pd.read_csv(active_etf_prices_path, index_col=0, parse_dates=True) if active_etf_prices_path.exists() else pd.DataFrame()
        df_inactive = pd.read_csv(inactive_etf_prices_path, index_col=0, parse_dates=True) if inactive_etf_prices_path.exists() else pd.DataFrame()

        if df_active.empty and df_inactive.empty:
            logging.error("Keine Preisdaten gefunden. Vorbereitung kann nicht gestartet werden.")
            sys.exit(1)

        # Kombiniert aktive und inaktive Preisdaten
        etf_prices_df = pd.concat([df_active, df_inactive], axis=1)
        etf_prices_df = etf_prices_df.loc[:, ~etf_prices_df.columns.duplicated()] # Entfernt doppelte Spalten nach dem Konkatenieren
        
        # Stellt sicher, dass das kombinierte Ranking für die ETF-Auswahl existiert
        if not combined_volatility_ranking_path.exists():
            logging.error(f"'{combined_volatility_ranking_path}' nicht gefunden. Bitte zuerst Schritt 3 ausführen.")
            sys.exit(1)
        ranking_df = pd.read_csv(combined_volatility_ranking_path)
        
        if ranking_df.empty:
            logging.error("Der Volatilitäts-Ranking-DataFrame ist leer. Keine ETFs für die Simulation auswählbar.")
            sys.exit(1)

        # Wählt die ETF-Symbole und den gemeinsamen Simulationszeitraum aus (mittels Sweep-Line-Algorithmus)
        selected_symbols, start_date, end_date = select_etf_symbols(config, ranking_df, etf_prices_df)
        if not selected_symbols:
            logging.error("Keine ETFs für die Simulation ausgewählt. Prozess wird beendet.")
            sys.exit(1)

        # Bereitet den finalen Simulations-DataFrame vor (enthält Preise, EMAs und Signale)
        simulation_df = prepare_simulation_dataframe(selected_symbols, etf_prices_df, start_date, end_date, config)
        if simulation_df.empty:
            logging.error("Der vorbereitete Simulations-DataFrame ist leer. Simulation kann nicht gestartet werden.")
            sys.exit(1)
        
        save_csv_with_summary(simulation_df, simulation_data_path, "Vorbereitete Simulationsdaten mit EMAs und Signalen", config)
        logging.info(f"--- SCHRITT 4: Datenvorbereitung abgeschlossen. Ergebnisse in '{simulation_data_path}' gespeichert. ---")

    # --- SCHRITT 5: Simulationen durchführen ---
    # Führt die DCA- und EMA-basierten Akkumulationsstrategie-Simulationen durch.
    if args.step5_run_simulation:
        logging.info("--- SCHRITT 5: Starte Strategie-Simulationen ---")
        if not simulation_data_path.exists():
            logging.error(f"'{simulation_data_path}' nicht gefunden. Bitte zuerst Schritt 4 ausführen.")
            sys.exit(1)
        
        # Lade die vorbereiteten Simulationsdaten
        sim_df = pd.read_csv(simulation_data_path, header=0, index_col=0, parse_dates=True)
        # Extrahiert die eindeutigen ETF-Symbole basierend auf den Preisdaten-Spalten
        selected_symbols = sorted(list(set([c.split('_')[0] for c in sim_df.columns if '_Price' in c])))
        
        if not selected_symbols:
            logging.error("Keine Symbole in den Simulationsdaten gefunden. Simulation kann nicht gestartet werden.")
            sys.exit(1)

        logging.info(f"Simuliere Strategien für {len(selected_symbols)} ETFs: {', '.join(selected_symbols)}")

        all_metrics = [] # Sammelt Performance-Metriken aller Strategien für alle ETFs
        dca_results_for_save = {} # Speichert DCA-Portfolio-Werte
        ema_results_for_save = {} # Speichert EMA-Portfolio-Werte und Cash-Bestände

        for symbol in selected_symbols:
            logging.info(f"--- Verarbeite ETF: {symbol} ---")
            # Filtert ETF-spezifische Daten aus dem Simulations-DataFrame
            etf_data_all_cols = sim_df.filter(like=f"{symbol}_")
            etf_data = etf_data_all_cols.copy()
            # Benennt Spalten um, um generische Namen für die Strategiefunktionen zu haben (z.B. 'GSC_Price' -> 'Price')
            etf_data.columns = [c.replace(f"{symbol}_", "") for c in etf_data.columns]
            
            if 'Price' not in etf_data.columns or etf_data['Price'].empty:
                logging.warning(f"Keine Preisdaten für {symbol} verfügbar. Überspringe Simulation.")
                continue

            # Berechnet das theoretisch investierte Kapital über den Simulationszeitraum
            num_months = len(etf_data['Price'].resample('M').first().dropna())
            total_invested_theoretical = config['simulation']['initial_investment'] + (num_months * config['simulation']['monthly_investment_amount'])
            logging.info(f"Für {symbol} wurden über {num_months} Monate theoretisch insgesamt {total_invested_theoretical:.2f}€ investiert.")

            # DCA Simulation durchführen
            dca_result_df = simulate_dca_strategy(etf_data['Price'], config)
            if not dca_result_df.empty:
                dca_results_for_save[symbol] = dca_result_df['Portfolio_Value']
                # Das tatsächlich investierte Kapital wird für die DCA-Metriken verwendet
                total_invested_dca_actual = dca_result_df['Invested_Capital'].iloc[-1]
                metrics = calculate_performance_metrics(dca_result_df['Portfolio_Value'], total_invested_dca_actual)
                metrics.update({'etf': symbol, 'strategy': 'DCA'})
                all_metrics.append(metrics)
            else:
                logging.warning(f"DCA-Simulation für {symbol} lieferte leere Ergebnisse. Keine Metriken berechnet.")

            # EMA Simulationen für alle konfigurierten Fenster durchführen
            ema_results_for_save[symbol] = {} # Dictionary zum Speichern der Ergebnisse pro Symbol und EMA-Fenster
            for window in config['simulation']['ema_windows']:
                ema_result_df = simulate_ema_accumulation_strategy(etf_data, window, config)
                if not ema_result_df.empty:
                    strategy_name = f'EMA_{window}'
                    ema_results_for_save[symbol][strategy_name] = ema_result_df # Speichert den gesamten DataFrame (Portfolio_Value, Cash_Balance)
                    
                    metrics = calculate_performance_metrics(ema_result_df['Portfolio_Value'], total_invested_theoretical)
                    metrics.update({'etf': symbol, 'strategy': strategy_name})
                    all_metrics.append(metrics)
                else:
                    logging.warning(f"EMA-Simulation ({window}) für {symbol} lieferte leere Ergebnisse. Keine Metriken berechnet.")

        # Speichern der Simulationsergebnisse in CSV-Dateien
        if dca_results_for_save:
            dca_final_df = pd.DataFrame(dca_results_for_save)
            save_csv_with_summary(dca_final_df, dca_results_path, "DCA Simulationsergebnisse", config)
        else:
            logging.warning("Keine DCA-Simulationsergebnisse zum Speichern vorhanden.")
        
        if ema_results_for_save:
            # Flacht das geschachtelte Dictionary in einen DataFrame für die Speicherung ab.
            # Spaltennamen werden im Format SYMBOL_STRATEGIE_METRIK (z.B. GSC_EMA_50_Portfolio_Value)
            all_ema_dfs_flat = {}
            for symbol, strategies_data in ema_results_for_save.items():
                for strategy_name, df_result in strategies_data.items():
                    for col in df_result.columns:
                        all_ema_dfs_flat[f"{symbol}_{strategy_name}_{col}"] = df_result[col]
            
            ema_final_df = pd.DataFrame(all_ema_dfs_flat)
            ema_final_df.index.name = 'Date' # Sicherstellen, dass der Indexname gesetzt ist
            save_csv_with_summary(ema_final_df, ema_results_path, "EMA Simulationsergebnisse", config)
        else:
            logging.warning("Keine EMA-Simulationsergebnisse zum Speichern vorhanden.")
        
        if all_metrics:
            metrics_df = pd.DataFrame(all_metrics)
            # Wählt nur die finalen Metrik-Spalten aus, die gespeichert und für Plots verwendet werden sollen
            final_metrics_cols = ['etf', 'strategy', 'final_value', 'cumulative_return', 'cagr', 'volatility']
            metrics_df = metrics_df[final_metrics_cols]
            save_csv_with_summary(metrics_df, performance_summary_path, "Performance-Zusammenfassung", config)
        else:
            logging.warning("Keine Performance-Metriken zum Speichern vorhanden.")
        
        logging.info("--- SCHRITT 5: Simulationen abgeschlossen. ---")

    # --- SCHRITT 6: Plots erstellen ---
    # Generiert verschiedene Arten von Plots zur Visualisierung der Simulationsergebnisse.
    if args.step6_generate_plots:
        logging.info("--- SCHRITT 6: Starte Plot-Erstellung ---")
        
        try:
            plots_dir = Path(config["general"]["plots_output_dir"])
            clear_directory(plots_dir)
            plots_dir.mkdir(parents=True, exist_ok=True) # Sicherstellen, dass der Ordner existiert

            simulation_data_df = pd.read_csv(simulation_data_path, index_col=0, parse_dates=True)
            dca_results_df = pd.read_csv(dca_results_path, index_col=0, parse_dates=True)
            ema_results_df = pd.read_csv(ema_results_path, index_col=0, parse_dates=True)
            metrics_df = pd.read_csv(performance_summary_path)
            
            selected_etfs = dca_results_df.columns.tolist()

        except FileNotFoundError as e:
            logging.error(f"Fehler beim Laden der Ergebnis-Dateien für die Plots: {e}")
            sys.exit(1)

        for etf_symbol in selected_etfs:
            logging.info(f"Erstelle individuellen Plot für ETF: {etf_symbol}")
            start_year = simulation_data_df.index.min().year
            end_year = simulation_data_df.index.max().year
            
            plot_strategy_comparison(
                dca_results_df[etf_symbol],
                ema_results_df.filter(like=f"{etf_symbol}_EMA"),
                etf_symbol,
                start_year,
                end_year,
                plots_dir / f"{etf_symbol}_strategy_comparison.png"
            )
            logging.info(f"Portfolio-Entwicklungs-Plot für {etf_symbol} gespeichert.")

        plot_group_bar_charts(
            metrics_df=metrics_df.copy(),
            selected_etfs=selected_etfs,
            value_to_plot='cumulative_return',
            title="Vergleich der kumulierten Renditen nach Volatilitäts-Gruppe", 
            y_label="Kumulierte Rendite (%)",
            filename=plots_dir / "final_cumulative_rendite_by_group.png"
        )
        logging.info(f"Vergleichs-Balkendiagramm nach Gruppen (Rendite) gespeichert.")

        plot_group_bar_charts(
            metrics_df=metrics_df.copy(),
            selected_etfs=selected_etfs,
            value_to_plot='cagr',
            title="Vergleich der Jährlichen Wachstumsrate (CAGR) nach Gruppe", 
            y_label="CAGR (%)",
            filename=plots_dir / "final_cagr_by_group.png"
        )
        logging.info(f"Vergleichs-Balkendiagramm nach Gruppen (CAGR) gespeichert.")

        plot_group_bar_charts(
            metrics_df=metrics_df.copy(),
            selected_etfs=selected_etfs,
            value_to_plot='volatility',
            title="Vergleich der Annualisierten Volatilität nach Gruppe", 
            y_label="Volatilität (%)",
            filename=plots_dir / "final_volatility_by_group.png"
        )
        logging.info(f"Vergleichs-Balkendiagramm nach Gruppen (Volatilität) gespeichert.")

        analysis_config = config.get('analysis', {})
        if analysis_config.get('forensic_analysis_enabled', False):
            forensic_etfs = analysis_config.get('forensic_analysis_etfs', [])
            for etf_symbol in forensic_etfs:
                if etf_symbol in selected_etfs:
                    logging.info(f"Erstelle forensischen Analyse-Plot für ETF: {etf_symbol}")
                    plot_forensic_analysis(
                        etf_symbol=etf_symbol,
                        sim_data=simulation_data_df,
                        dca_results=dca_results_df,
                        ema_results=ema_results_df,
                        config=config,
                        filename=plots_dir / f"forensic_{etf_symbol}_analysis.png"
                    )
                    logging.info(f"Forensischer Analyse-Plot für {etf_symbol} gespeichert.")

        logging.info("--- SCHRITT 6: Plot-Erstellung abgeschlossen. ---")
        
if __name__ == "__main__":
    main()