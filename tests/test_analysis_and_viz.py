import pandas as pd
import pytest
import logging # Notwendig für den Test, um auf Logging-Warnungen zu prüfen

from analysis_and_viz import calculate_performance_metrics

def test_calculate_performance_metrics_positive_return(performance_metrics_series):
    """
    Testet die Metrikberechnung für einen einfachen, positiven Fall.
    Portfolio steigt von 1000 auf 1200 bei 1000 investiertem Kapital.
    """
    total_invested = 1000.0
    metrics = calculate_performance_metrics(performance_metrics_series, total_invested)

    # Erwartete Rendite: (1200 - 1000) / 1000 = 0.2 -> 20%
    expected_cumulative_return = 20.0

    assert metrics['final_value'] == 1200.0
    assert metrics['cumulative_return'] == pytest.approx(expected_cumulative_return)
    # CAGR ist leicht über 20%, da der Zeitraum (364 Tage) etwas kürzer als
    # das Annualisierungs-Jahr (365.25 Tage) ist.
    # (1.2**(365.25/364) - 1) * 100 = 20.075...
    assert metrics['cagr'] == pytest.approx(20.075156)

def test_calculate_performance_metrics_negative_return(performance_metrics_series):
    """
    Testet die Metrikberechnung für einen negativen Fall.
    Portfolio steigt von 1000 auf 1200, aber es wurden 1500 investiert.
    """
    total_invested = 1500.0
    metrics = calculate_performance_metrics(performance_metrics_series, total_invested)

    # Erwartete Rendite: (1200 - 1500) / 1500 = -0.2 -> -20%
    expected_cumulative_return = -20.0
    
    # Korrigierter erwarteter CAGR-Wert basierend auf genauer Berechnung
    # CAGR = (0.8**(365.25/364) - 1) * 100 = -20.061279691442145
    expected_cagr = -20.061279691442145

    assert metrics['final_value'] == 1200.0
    assert metrics['cumulative_return'] == pytest.approx(expected_cumulative_return)
    assert metrics['cagr'] == pytest.approx(expected_cagr)


def test_calculate_performance_metrics_empty_input(caplog):
    """
    Testet das Verhalten der Metrikberechnung bei einer leeren Eingabe-Serie.
    Es sollte ein leerer Dictionary mit Standardwerten zurückgegeben und eine Warnung geloggt werden.
    """
    empty_series = pd.Series([], dtype=float)
    
    with caplog.at_level(logging.WARNING):
        metrics = calculate_performance_metrics(empty_series, 1000.0)
    
    assert metrics['final_value'] == 0.0
    assert metrics['cumulative_return'] == 0.0
    assert "Nicht genügend Daten für die Performance-Metriken Berechnung vorhanden." in caplog.text


def test_calculate_performance_metrics_zero_investment():
    """
    Testet das Verhalten der Metrikberechnung bei einer Investition von Null,
    um DivisionByZero-Fehler zu vermeiden und korrekte Null-Renditen zurückzugeben.
    """
    series = pd.Series([100, 110], index=pd.to_datetime(['2023-01-01', '2023-01-02']))
    metrics = calculate_performance_metrics(series, 0.0)
    assert metrics['cumulative_return'] == 0.0
    assert metrics['cagr'] == 0.0