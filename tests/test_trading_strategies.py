import pandas as pd
import pytest
from trading_strategies import simulate_dca_strategy, simulate_ema_accumulation_strategy

def test_dca_strategy_core_logic(dca_price_series, sample_config):
    """
    Testet die Kernfunktionalität der DCA-Strategie mit einfachen Daten.
    Erwartung: 2 Investitionen (Jan, Feb) von je 100€.
    """
    result_df = simulate_dca_strategy(dca_price_series, sample_config)

    # 1. Überprüfung der Eingaben
    assert not result_df.empty
    assert len(result_df) == len(dca_price_series)

    # 2. Manuelle Berechnung des erwarteten Ergebnisses
    # Investition 1 (Jan): 100€ / 100.0€/Anteil = 1.0 Anteile
    # Investition 2 (Feb): 100€ / 110.0€/Anteil = 0.90909... Anteile
    expected_shares = 1.0 + (100.0 / 110.0)
    final_price = dca_price_series.iloc[-1]
    expected_final_value = expected_shares * final_price

    # 3. Überprüfung der Ergebnisse
    assert result_df['Invested_Capital'].iloc[-1] == 200.0
    assert result_df['Shares_Owned'].iloc[-1] == pytest.approx(expected_shares)
    assert result_df['Portfolio_Value'].iloc[-1] == pytest.approx(expected_final_value)

def test_ema_strategy_core_logic(ema_test_data, sample_config):
    """
    Testet die Kernfunktionalität der EMA-Strategie mit einem vordefinierten Kaufsignal.
    Erwartung: Kapital wird 2 Monate angesammelt (200€) und dann beim Signal investiert.
    Prüft sowohl Portfolio-Wert als auch Cash-Bestand.
    """
    result_df = simulate_ema_accumulation_strategy(ema_test_data, 10, sample_config) # '10' ist das EMA-Fenster

    # 1. Überprüfung der Eingaben
    assert not result_df.empty
    assert 'Portfolio_Value' in result_df.columns
    assert 'Cash_Balance' in result_df.columns

    # 2. Manuelle Berechnung
    # Kapital angesammelt: 100€ (Jan) + 100€ (Feb) = 200€ (bis zum Kaufsignal)
    # Kaufsignal am 2023-02-02 zum Preis von 95.0€
    shares_bought = 200.0 / 95.0
    final_price = ema_test_data['Price'].iloc[-1]
    expected_final_value = shares_bought * final_price

    # 3. Überprüfung der Ergebnisse
    assert result_df['Portfolio_Value'].iloc[-1] == pytest.approx(expected_final_value)
    
    # Vor dem Kaufsignal (z.B. am 2023-02-01, da Signal am 02.02) sollte der Portfolio-Wert dem angesammelten Cash entsprechen
    assert result_df['Portfolio_Value'].loc['2023-02-01'] == pytest.approx(200.0)
    assert result_df['Cash_Balance'].loc['2023-02-01'] == pytest.approx(200.0)

    # Nach dem Kaufsignal sollte der Cash-Bestand 0 sein (wenn alles investiert wurde)
    assert result_df['Cash_Balance'].loc['2023-02-02'] == pytest.approx(0.0)


def test_dca_strategy_empty_input(sample_config):
    """
    Testet das Verhalten der DCA-Strategie bei leerer Preis-Serie.
    Es sollte ein leerer DataFrame mit den erwarteten Spalten zurückgegeben werden.
    """
    empty_series = pd.Series([], dtype=float)
    result_df = simulate_dca_strategy(empty_series, sample_config)
    assert result_df.empty
    # Prüft, dass auch ein leerer DF die erwarteten Spalten hat
    assert 'Portfolio_Value' in result_df.columns
    assert 'Invested_Capital' in result_df.columns
    assert 'Shares_Owned' in result_df.columns


def test_ema_strategy_empty_input(sample_config):
    """
    Testet das Verhalten der EMA-Strategie bei leerem Eingabe-DataFrame.
    Es sollte ein leerer DataFrame mit den erwarteten Spalten zurückgegeben werden.
    """
    # Erstellt einen leeren DataFrame, aber mit den Spalten, die die Funktion erwartet, falls sie Daten hätte
    empty_df = pd.DataFrame(columns=['Price', 'Signal_10']) 
    result_df = simulate_ema_accumulation_strategy(empty_df, 10, sample_config)
    assert result_df.empty
    # Prüft, dass auch ein leerer DF die erwarteten Spalten hat
    assert 'Portfolio_Value' in result_df.columns
    assert 'Cash_Balance' in result_df.columns