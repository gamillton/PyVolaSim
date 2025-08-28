import pytest
import pandas as pd
import numpy as np
import logging # Muss importiert werden, um caplog.at_level zu verwenden

# Fixture für eine minimale Konfiguration für Tests
@pytest.fixture
def sample_config():
    """
    Eine minimale, nachvollziehbare Konfiguration für Tests.
    Enthält Einstellungen für Simulation und Volatilitätsberechnung.
    """
    return {
        "simulation": {
            "initial_investment": 0.0,
            "monthly_investment_amount": 100.0,
            "ema_windows": [10, 20], # Kleinere EMA-Fenster für Test-Performance
            "forensic_analysis_etfs": ["ETF_A"] # Beispiel-ETF für forensische Analyse in Tests
        },
        "volatility_calculation": {
            "exclusion_criteria": [
                "nan_volatility",
                "zero_volatility",
                "too_few_returns"
            ],
            "min_returns_threshold": 50 # Niedrigerer Schwellenwert für Tests zur einfacheren Auslösung von Ausschlüssen
        },
        "general": { # Ein leeres general-dict für save_csv_with_summary-Aufrufe, die es erwarten könnten
            "etf_listing_output_header": ["symbol", "name", "ipoDate", "delistingDate"]
        } 
    }

# Fixture für Preisdaten für DCA-Tests
@pytest.fixture
def dca_price_series():
    """
    Eine einfache Preis-Serie über 2 Monate für den DCA-Test.
    Simuliert Investitionen am ersten Handelstag jedes Monats.
    """
    dates = pd.date_range(start='2023-01-01', periods=40, freq='D')
    # Einfache Preise: 100 am ersten Tag, 110 am ersten Tag des zweiten Monats
    prices = [100.0] * 31 + [110.0] * 9
    return pd.Series(prices, index=dates)

# Fixture für Testdaten für EMA-Strategie
@pytest.fixture
def ema_test_data():
    """
    Ein DataFrame mit Preisen und einem vordefinierten Kaufsignal für den EMA-Test.
    Das Signal wird am 2023-02-02 ausgelöst.
    """
    dates = pd.date_range(start='2023-01-01', periods=40, freq='D')
    prices = [100.0] * 40
    prices[32] = 95.0 # Kurs fällt unter EMA
    
    signals = [False] * 40
    signals[32] = True # Kaufsignal

    df = pd.DataFrame({
        'Price': prices,
        'Signal_10': signals # Testen mit EMA 10
    }, index=dates)
    return df

# Fixture für Portfolio-Wertentwicklungsdaten für Metrik-Tests
@pytest.fixture
def performance_metrics_series():
    """
    Eine einfache Portfolio-Wertentwicklung für Metrik-Tests.
    Start: 1000, Ende: 1200.
    """
    dates = pd.date_range(start='2023-01-01', periods=365, freq='D')
    # Erzeuge eine Serie mit einem linearen Anstieg von 1000 auf 1200 über 365 Tage.
    # np.linspace ist dafür das ideale Werkzeug.
    values = np.linspace(start=1000, stop=1200, num=365)
    return pd.Series(values, index=dates)

# Fixture für Volatilitäts-Testdaten
@pytest.fixture
def volatility_test_df():
    """
    Ein DataFrame zum Testen der Volatilitätsberechnung und der Ausschlusskriterien.
    - ETF_A: Gültig, sollte im Ergebnis sein.
    - ETF_B: Konstante Preise -> Null-Volatilität, sollte ausgeschlossen werden.
    - ETF_C: Zu wenige Datenpunkte, sollte ausgeschlossen werden.
    - ETF_D: Nur NaNs, sollte ausgeschlossen werden.
    """
    dates_long = pd.date_range(start='2023-01-01', periods=100, freq='D')
    dates_short = pd.date_range(start='2023-01-01', periods=10, freq='D')

    df = pd.DataFrame(index=dates_long)
    df['ETF_A'] = np.linspace(100, 120, 100) # Normale, volatile Serie
    df['ETF_B'] = 100.0 # Konstante Preise
    df['ETF_C'] = pd.Series(np.linspace(100, 110, 10), index=dates_short) # Zu kurz
    df['ETF_D'] = np.nan # Nur NaNs

    return df

# Fixture für simulierte API-Listen-Daten
@pytest.fixture
def mock_api_listing_data():
    """
    Simuliert die rohe CSV-Antwort der Alpha Vantage API für die ETF-Liste.
    Enthält:
    - Einen gültigen NYSE ARCA ETF (sollte bleiben)
    - Einen ETF von einer anderen Börse (sollte gefiltert werden)
    - Einen Stock (kein ETF, sollte gefiltert werden)
    """
    header = ['symbol', 'name', 'exchange', 'assetType', 'ipoDate', 'delistingDate', 'status']
    active_data = [
        header,
        ['ARCA_ETF', 'Test ETF 1', 'NYSE ARCA', 'ETF', '2020-01-01', 'null', 'Active'],
        ['NASDAQ_ETF', 'Test ETF 2', 'NASDAQ', 'ETF', '2020-01-01', 'null', 'Active'],
        ['AAPL', 'Apple Inc', 'NASDAQ', 'Stock', '1980-12-12', 'null', 'Active']
    ]
    inactive_data = [header] # Leere inaktive Liste für diesen Test
    return active_data, inactive_data

# Fixture für "schmutzige" API-Listen-Daten für Integritäts-Checks
@pytest.fixture
def dirty_api_listing_data():
    """
    Simuliert eine rohe, "schmutzige" CSV-Antwort der API,
    um die Datenintegritäts-Checks in `filter_etfs_from_list` zu testen.
    """
    header = ['symbol', 'name', 'exchange', 'assetType', 'ipoDate', 'delistingDate', 'status']
    
    # Enthält: Duplikat, aktiver ETF mit Delisting-Datum, nicht-ARCA ETF
    active_data = [
        header,
        ['GOOD_A', 'Good Active ETF', 'NYSE ARCA', 'ETF', '2010-01-01', 'null', 'Active'],
        ['DUPLICATE', 'Duplicate ETF', 'NYSE ARCA', 'ETF', '2011-01-01', 'null', 'Active'],
        ['ACTIVE_DELISTED', 'Active with Delist Date', 'NYSE ARCA', 'ETF', '2012-01-01', '2022-01-01', 'Active'],
        ['NOT_ARCA', 'Another Exchange ETF', 'NASDAQ', 'ETF', '2010-01-01', 'null', 'Active']
    ]
    
    # Enthält: Duplikat, inaktiver ohne Delisting-Datum, Delisting vor IPO
    inactive_data = [
        header,
        ['GOOD_I', 'Good Inactive ETF', 'NYSE ARCA', 'ETF', '2013-01-01', '2020-01-01', 'Delisted'],
        ['DUPLICATE', 'Duplicate ETF', 'NYSE ARCA', 'ETF', '2011-01-01', '2021-01-01', 'Delisted'],
        ['INACTIVE_NODATE', 'Inactive without Date', 'NYSE ARCA', 'ETF', '2014-01-01', 'null', 'Delisted'],
        ['TIME_TRAVELER', 'Delisted before IPO', 'NYSE ARCA', 'ETF', '2016-01-01', '2015-01-01', 'Delisted']
    ]
    
    return active_data, inactive_data

# Fixture für simulierte Tagesdaten-API-Antworten
@pytest.fixture
def mock_daily_data_api_responses():
    """
    Simuliert verschiedene JSON-Antworten der TIME_SERIES_DAILY_ADJUSTED API.
    """
    return {
        "GOOD_ETF": {
            "Meta Data": {"2. Symbol": "GOOD_ETF"},
            "Time Series (Daily)": {
                "2023-01-02": {"5. adjusted close": "101.0"},
                "2023-01-01": {"5. adjusted close": "100.0"}
            }
        },
        "GOOD_ETF_LATE": {
            "Meta Data": {"2. Symbol": "GOOD_ETF_LATE"},
            "Time Series (Daily)": {
                "2023-01-03": {"5. adjusted close": "201.0"},
                "2023-01-02": {"5. adjusted close": "200.0"}
            }
        },
        "BAD_ETF": {
            "Error Message": "Invalid API call. Please check your parameters."
        },
        "RATE_LIMIT_ETF": {
            "Note": "Thank you for using Alpha Vantage! Our standard API call frequency is 5 calls per minute and 500 calls per day."
        },
        "EMPTY_TIMESERIES_ETF": {
            "Meta Data": {"2. Symbol": "EMPTY_TIMESERIES_ETF"},
            "Time Series (Daily)": {}
        }
    }

# Fixture für Eingabedaten von prepare_simulation_dataframe
@pytest.fixture
def simulation_data_input(sample_config):
    """
    Stellt die Eingabedaten für `prepare_simulation_dataframe` bereit.
    Enthält ein klares Crossover-Event für Signal-Tests.
    """
    dates = pd.date_range(start='2023-01-01', end='2023-01-31', freq='D')
    prices = np.linspace(100, 110, len(dates))
    
    # Erzeuge ein Crossover-Event: Preis fällt stark unter den EMA
    prices[20] = 95  # Starker Preisverfall am 21. Januar
    
    prices_df = pd.DataFrame({'ETF_A': prices}, index=dates)

    return {
        "symbols": ["ETF_A"],
        "prices_df": prices_df,
        "start_date": pd.to_datetime('2023-01-01'),
        "end_date": pd.to_datetime('2023-01-31'),
        "config": sample_config
    }

# Fixture für Sweep-Line-Algorithmus-Tests
@pytest.fixture
def sweep_line_input(sample_config):
    """
    Stellt Eingabedaten für den select_etfs_by_sweep_line Test bereit.
    - ETF_H1/H2: High-Vol, unterschiedliche Lebensdauern
    - ETF_L1/L2: Low-Vol, unterschiedliche Lebensdauern
    - Das optimale Intervall für 1 High und 1 Low ETF ist zwischen H2 und L2.
    """
    # Ranking: H1, H2 sind High-Vol; L1, L2 sind Low-Vol
    ranking_df = pd.DataFrame({
        'Symbol': ['H1', 'H2', 'M1', 'M2', 'L1', 'L2'],
        'Rang': [1, 2, 3, 4, 5, 6],
        'Status': ['active'] * 6 # Für Kompatibilität mit dem selekt_etfs_symbols Output
    })

    # Preise mit überlappenden, aber unterschiedlichen Zeiträumen
    dates = pd.date_range(start='2020-01-01', end='2021-12-31')
    prices_df = pd.DataFrame(index=dates)
    prices_df['H1'] = pd.Series(100, index=pd.date_range(start='2020-01-01', end='2020-12-31'))
    prices_df['H2'] = pd.Series(100, index=pd.date_range(start='2020-06-01', end='2021-06-30'))
    prices_df['L1'] = pd.Series(100, index=pd.date_range(start='2020-02-01', end='2021-02-28'))
    prices_df['L2'] = pd.Series(100, index=pd.date_range(start='2020-04-01', end='2021-04-30'))
    prices_df['M1'] = pd.Series(100, index=pd.date_range(start='2020-03-01', end='2021-01-15'))
    prices_df['M2'] = pd.Series(100, index=pd.date_range(start='2020-05-01', end='2021-07-31'))

    # Konfiguration, die 1 High und 1 Low ETF verlangt
    config = sample_config.copy()
    config['simulation']['selection_volatility_bands'] = {'high': 1, 'medium': 0, 'low': 1}
    config['simulation']['ema_windows'] = [10] # Kleines Fenster für den Test
    config['simulation']['start_date'] = '2000-01-01' # Notwendig für die Funktion
    config['simulation']['end_date'] = '2025-12-31'   # Notwendig für die Funktion

    return ranking_df, prices_df, config