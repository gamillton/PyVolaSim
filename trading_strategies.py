import pandas as pd
import numpy as np
import logging
 
def simulate_dca_strategy(prices: pd.Series, config: dict) -> pd.DataFrame:
    """
    Simuliert eine Dollar-Cost Averaging (DCA) Anlagestrategie.
    Investiert einen anfänglichen Betrag und anschließend monatlich einen festen Betrag am ersten Handelstag des Monats.
    """
    logging.info("Starte DCA-Simulation...")
    initial_investment = config['simulation']['initial_investment']
    monthly_investment_amount = config['simulation']['monthly_investment_amount']
 
    simulation_prices = prices.dropna() # Entfernt NaN-Werte aus der Preisreihe
    if simulation_prices.empty:
        logging.warning("Leere Preis-Serie für DCA-Simulation erhalten. Keine Simulation durchgeführt.")
        # Erzeuge leeren DataFrame mit expliziten Spaltennamen, um Kompatibilität mit nachfolgendem Code zu gewährleisten
        return pd.DataFrame(columns=['Invested_Capital', 'Shares_Owned', 'Portfolio_Value'])

    simulation_prices = simulation_prices.sort_index(ascending=True) # Stellt sicher, dass die Preise chronologisch sortiert sind
    
    dates = [] # Speichert die Datumsindizes
    invested_capital_history = [] # Verfolgt das kumulierte investierte Kapital
    shares_owned_history = [] # Verfolgt die Anzahl der gehaltenen Anteile
    portfolio_values = [] # Verfolgt den Wert des Portfolios über die Zeit

    current_invested_capital = 0.0
    current_shares_owned = 0.0

    # Bestimmt die genauen Tage, an denen monatliche Investitionen erfolgen sollen (erster Handelstag jedes Monats)
    investment_dates = simulation_prices.groupby(
        [simulation_prices.index.year, simulation_prices.index.month]
    ).head(1).index # Nimmt den ersten Handelstag jedes Monats

    # Iteriert über alle Tage im Simulationszeitraum, um eine lückenlose Historie der Portfolio-Werte zu erstellen
    for i, (current_date, current_price) in enumerate(simulation_prices.items()):
        # Einmalige Startinvestition am allerersten Handelstag der Simulation
        if i == 0 and initial_investment > 0:
            if current_price > 0: # Vermeidet Division durch Null
                current_shares_owned += initial_investment / current_price
            current_invested_capital += initial_investment
        
        # Regelmäßige monatliche Investition an den festgelegten Investment-Tagen
        if current_date in investment_dates:
            if current_price > 0:
                current_shares_owned += monthly_investment_amount / current_price
            current_invested_capital += monthly_investment_amount
        
        # Berechnet den Portfoliowert für den aktuellen Tag
        if pd.isna(current_price) or current_price <= 0:
            # Falls der aktuelle Preis ungültig ist (z.B. NaN oder 0), wird der letzte bekannte Portfoliowert fortgeschrieben.
            current_portfolio_value = portfolio_values[-1] if portfolio_values else 0.0
        else:
            current_portfolio_value = current_shares_owned * current_price

        dates.append(current_date)
        invested_capital_history.append(current_invested_capital)
        shares_owned_history.append(current_shares_owned)
        portfolio_values.append(current_portfolio_value)

    if not dates: # Dies ist ein Fallback, falls die Liste aus irgendeinem Grund leer bleibt
        return pd.DataFrame(columns=['Invested_Capital', 'Shares_Owned', 'Portfolio_Value'])

    # Erstellt einen DataFrame mit den Simulationsergebnissen
    result_df = pd.DataFrame({
        'Invested_Capital': invested_capital_history,
        'Shares_Owned': shares_owned_history,
        'Portfolio_Value': portfolio_values
    }, index=pd.to_datetime(dates))
    result_df.index.name = 'Date' # Benennt den Index für bessere Lesbarkeit

    return result_df

def simulate_ema_accumulation_strategy(etf_data: pd.DataFrame, ema_window: int, config: dict) -> pd.DataFrame:
    """
    Simuliert eine EMA-basierte Akkumulationsstrategie:
    Kapital wird monatlich zugeführt und nur investiert, wenn ein Kaufsignal vorliegt (Kurs kreuzt EMA von oben nach unten).
    Nicht investiertes Kapital bleibt als Cash-Bestand erhalten.
    """
    logging.info(f"Starte EMA({ema_window})-Simulation...")
    initial_investment = config['simulation']['initial_investment']
    monthly_investment_amount = config['simulation']['monthly_investment_amount']
    
    if etf_data.empty:
        logging.warning(f"Leerer DataFrame für EMA({ema_window})-Simulation erhalten. Keine Simulation durchgeführt.")
        # Erzeuge leeren DataFrame mit expliziten Spaltennamen, um Kompatibilität mit nachfolgendem Code zu gewährleisten
        return pd.DataFrame(columns=['Portfolio_Value', 'Cash_Balance'])

    prices = etf_data['Price'] # Die Preisreihe des ETFs
    buy_signals = etf_data[f'Signal_{ema_window}'] # Die berechneten Kaufsignale für das spezifische EMA-Fenster
    
    dates = []
    portfolio_values = []
    cash_history = [] # Speichert den Cash-Bestand über die Zeit

    cash = initial_investment # Initialer Cash-Bestand
    shares_owned = 0.0 # Initial keine Anteile
    
    # Bestimmt die genauen Tage, an denen Kapital monatlich zugeführt wird (erster Handelstag des Monats)
    injection_dates = prices.groupby(
        [prices.index.year, prices.index.month]
    ).head(1).index

    # Iteriert über jeden Tag im Simulationszeitraum
    for current_date, current_price in prices.items():
        # Monatliche Kapitalzuführung am Anfang eines neuen Monats
        if current_date in injection_dates:
            cash += monthly_investment_amount

        # Prüft auf Kaufsignal und ob genügend Cash und ein gültiger Preis vorhanden sind
        if buy_signals.loc[current_date] and cash > 0 and current_price > 0:
            shares_bought = cash / current_price # Kauft Anteile mit dem gesamten verfügbaren Cash
            shares_owned += shares_bought
            cash = 0.0 # Cash-Bestand wird auf 0 gesetzt, da alles investiert wurde
        
        # Berechnet den Portfoliowert für den aktuellen Tag (Aktienwert + verbleibendes Cash)
        if pd.isna(current_price) or current_price <= 0:
            # Falls der aktuelle Preis ungültig ist, wird der letzte bekannte Portfoliowert (oder nur Cash) fortgeschrieben
            portfolio_value = portfolio_values[-1] if portfolio_values else cash
        else:
            portfolio_value = shares_owned * current_price + cash
        
        dates.append(current_date)
        portfolio_values.append(portfolio_value)
        cash_history.append(cash) # Speichert den aktuellen Cash-Bestand

    if not dates: # Dies ist ein Fallback, falls die Liste aus irgendeinem Grund leer bleibt
        return pd.DataFrame(columns=['Portfolio_Value', 'Cash_Balance'])

    # Erstellt einen DataFrame mit den Simulationsergebnissen und dem Cash-Bestand
    result_df = pd.DataFrame({
        'Portfolio_Value': portfolio_values,
        'Cash_Balance': cash_history
    }, index=pd.to_datetime(dates))
    result_df.index.name = 'Date' # Benennt den Index für bessere Lesbarkeit

    return result_df