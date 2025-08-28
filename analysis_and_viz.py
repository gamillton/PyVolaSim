import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
import logging
import locale

# Globale Einstellungen für alle Plots
plt.rcParams.update({
    'font.size': 12,        # Standard-Schriftgröße
    'axes.labelsize': 14,   # Schriftgröße für Achsen-Labels
    'axes.titlesize': 16,   # Schriftgröße für Titel
    'legend.fontsize': 12,  # Schriftgröße für Legenden
    'xtick.labelsize': 12,  # Schriftgröße für x-Achsen-Werte
    'ytick.labelsize': 12,  # Schriftgröße für y-Achsen-Werte
})

def calculate_performance_metrics(portfolio_values: pd.Series, total_invested: float) -> dict:
    """
    Berechnet wesentliche Performance-Metriken für eine Portfolio-Zeitreihe.

    Zu den berechneten Metriken gehören der Endwert, die kumulative Rendite,
    die annualisierte Wachstumsrate (CAGR) und die annualisierte Volatilität.
    """
    if portfolio_values.empty or len(portfolio_values) < 2 or total_invested <= 0:   
        logging.warning("Nicht genügend Daten für die Performance-Metriken Berechnung vorhanden.")
        return {'final_value': 0.0, 'cumulative_return': 0.0, 'cagr': 0.0, 'volatility': 0.0}
  
    final_value = portfolio_values.iloc[-1]
    cumulative_return = (final_value - total_invested) / total_invested * 100
    
    # Berechne die Anzahl der Jahre für die CAGR-Berechnung
    years = (portfolio_values.index.max() - portfolio_values.index.min()).days / 365.25
    cagr = ((final_value / total_invested)**(1 / years) - 1) * 100 if years > 0 and final_value > 0 else 0.0
    
    # Berechne die annualisierte Volatilität aus den täglichen Renditen
    daily_returns = portfolio_values.pct_change().dropna()
    volatility = daily_returns.std() * np.sqrt(252) * 100 if not daily_returns.empty else 0.0
    
    return {
        'final_value': final_value,
        'cumulative_return': cumulative_return,
        'cagr': cagr,
        'volatility': volatility
    }

def plot_strategy_comparison(dca_results, ema_results_filtered, symbol, start_year, end_year, filename):
    """
    Erstellt und speichert einen Linienplot zum Vergleich der DCA- und EMA-Strategien.
    """
    try:
        locale.setlocale(locale.LC_TIME, 'de_DE.UTF-8')
    except locale.Error:
        logging.warning("Deutsches locale 'de_DE.UTF-8' nicht gefunden. Datumsachse bleibt im Standardformat.")

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(8, 4.5))
    
    plt.plot(dca_results.index, dca_results, label='DCA Strategie', color='royalblue', linewidth=2)

    colors = ['#E53935', '#43A047', '#8E24AA'] # Rot, Grün, Lila
    for i, column in enumerate(ema_results_filtered.columns):
        if 'Portfolio_Value' in column:
            label = column.replace(f'{symbol}_', '').replace('_Portfolio_Value', ' Strategie')
            plt.plot(ema_results_filtered.index, ema_results_filtered[column], label=label, color=colors[i % len(colors)], alpha=0.9)

    plt.xlabel('Jahr', fontsize=12)
    plt.ylabel('Portfolio Wert (€)', fontsize=12)
    plt.legend(fontsize=10, loc='best')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def plot_group_bar_charts(metrics_df, selected_etfs, value_to_plot, title, y_label, filename):
    """
    Erstellt ein Balkendiagramm, das Performance-Metriken nach Volatilitätsgruppen darstellt.

    Die Funktion erstellt drei Subplots, einen für jede Gruppe (Hoch, Mittel, Niedrig),
    und vergleicht die Performance der verschiedenen Anlagestrategien für die ETFs
    innerhalb jeder Gruppe.
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=False)

    def german_format(x, pos):
        return f'{x:.1f}'.replace('.', ',')

    # Definiert die Gruppen basierend auf einer festen Zuordnung (könnte dynamisch aus Ranking erfolgen)
    groups = {
        "Hoch-Volatilitäts-Gruppe": [s for s in selected_etfs if s in ['GSC', 'ERY', 'ERX']],
        "Mittel-Volatilitäts-Gruppe": [s for s in selected_etfs if s in ['SH', 'DGZ', 'IVE', 'GII']],
        "Niedrig-Volatilitäts-Gruppe": [s for s in selected_etfs if s in ['STPZ', 'PVI', 'BIL']]
    }
    
    for i, (group_title, symbols) in enumerate(groups.items()):
        ax = axes[i]
        group_symbols = [s for s in symbols if s in selected_etfs]
        if not group_symbols: 
            ax.set_visible(False)
            continue
        
        # Bereitet die Daten für das Balkendiagramm vor
        group_df = metrics_df[metrics_df['etf'].isin(group_symbols)]
        pivot_df = group_df.pivot(index='etf', columns='strategy', values=value_to_plot)
        pivot_df = pivot_df.reindex(group_symbols).dropna(how='all')

        pivot_df.plot(kind='bar', ax=ax, width=0.8, edgecolor='black', legend=(i == 1),
                      color=['royalblue', '#E53935', '#43A047', '#8E24AA'])
        
        ax.set_title(group_title, fontsize=14)
        ax.set_ylabel(y_label, fontsize=12)
        ax.set_xlabel(None)
        ax.tick_params(axis='x', rotation=0, labelsize=11)        
        
        min_val = pivot_df.min().min()
        max_val = pivot_df.max().max()
        padding = (max_val - min_val) * 0.15
        ax.set_ylim(min_val - padding, max_val + padding)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4, integer=False))       
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(german_format))        
        
        for container in ax.containers:
            ax.bar_label(container, fmt=lambda x: f'{x:.1f}'.replace('.', ','), fontsize=10, padding=3)

    if fig.legends:
        fig.legends[0].set_title("Strategie")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(filename, dpi=300)
    plt.close()

def plot_forensic_analysis(etf_symbol, sim_data, dca_results, ema_results, config, filename):
    """
    Erstellt einen detaillierten "forensischen" Analyse-Plot für einen einzelnen ETF.

    Der Plot besteht aus drei Subplots:
    1.  Vergleich der Portfolio-Performance von DCA- und EMA-Strategie.
    2.  Darstellung des ETF-Kurses, des EMA und der EMA-Kaufsignale.
    3.  Verlauf des nicht investierten Cash-Bestands der EMA-Strategie.
    
    Ein optionaler Zoom auf einen bestimmten Zeitraum ist über die Konfiguration möglich.
    """
    try:
        locale.setlocale(locale.LC_TIME, 'de_DE.UTF-8')
    except locale.Error:
        logging.warning("Deutsches locale 'de_DE.UTF-8' nicht gefunden. Datumsachse bleibt im Standardformat.")

    def german_format(x, pos):
        return f'{x:.1f}'.replace('.', ',')

    plt.style.use('seaborn-v0_8-whitegrid')
    analysis_config = config.get('analysis', {})
    ema_window = analysis_config.get('forensic_analysis_ema_to_show', 50)
    
    # Daten für den Plot vorbereiten
    plot_data = sim_data[[f'{etf_symbol}_Price', f'{etf_symbol}_EMA_{ema_window}']].copy()
    plot_data['DCA_Value'] = dca_results[etf_symbol]
    plot_data['EMA_Value'] = ema_results[f'{etf_symbol}_EMA_{ema_window}_Portfolio_Value']
    plot_data['EMA_Cash'] = ema_results[f'{etf_symbol}_EMA_{ema_window}_Cash_Balance']
    boolean_mask = (sim_data[f'{etf_symbol}_Signal_{ema_window}'] == True)
    buy_dates = sim_data[boolean_mask].index

    # Optionaler Zoom auf einen bestimmten Zeitraum
    zoom_start = analysis_config.get('forensic_analysis_zoom_start')
    zoom_end = analysis_config.get('forensic_analysis_zoom_end')
    zoom_title_suffix = ""
    if zoom_start and zoom_end:
        plot_data = plot_data.loc[zoom_start:zoom_end]
        buy_dates = buy_dates[(buy_dates >= pd.to_datetime(zoom_start)) & (buy_dates <= pd.to_datetime(zoom_end))]
        zoom_title_suffix = f" (Zoom {pd.to_datetime(zoom_start).year})"

    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)

    # Subplot 1: Performance-Vergleich
    plot_data['DCA_Value'].plot(ax=axes[0], label='DCA Strategie', color='royalblue')
    plot_data['EMA_Value'].plot(ax=axes[0], label=f'EMA {ema_window} Strategie', color='red')
    axes[0].set_ylabel('Portfolio Wert (€)')
    axes[0].set_title('1. Performance-Vergleich der Strategien')
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(german_format))
    axes[0].legend(loc='best')

    # Subplot 2: Kursverlauf und Kaufsignale
    plot_data[f'{etf_symbol}_Price'].plot(ax=axes[1], label='ETF Kurs', color='black', alpha=0.8)
    plot_data[f'{etf_symbol}_EMA_{ema_window}'].plot(ax=axes[1], label=f'EMA {ema_window}', color='darkorange', linestyle='--')
    for date in buy_dates:
        axes[1].axvline(x=date, color='green', linestyle='--', alpha=0.6, linewidth=1.2)
    if not buy_dates.empty: # Fügt ein Label für das erste Kaufsignal hinzu
        axes[1].axvline(x=buy_dates[0], color='green', linestyle='--', alpha=0.6, label=f'Kaufsignal (EMA {ema_window})')
    axes[1].set_ylabel('Preis (€)')
    axes[1].set_title('2. Kursverlauf & EMA-Kaufsignale')
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(german_format))
    axes[1].legend(loc='best')

    # Subplot 3: Cash-Bestand der EMA-Strategie
    plot_data['EMA_Cash'].plot(ax=axes[2], label=f'Cash-Bestand (EMA {ema_window})', color='purple')
    axes[2].set_xlabel('Datum')
    axes[2].set_ylabel('Cash Wert (€)')
    axes[2].set_title('3. Gehaltener Cash-Bestand der EMA-Strategie')
    axes[2].yaxis.set_major_formatter(mticker.FuncFormatter(german_format))
    axes[2].legend(loc='best')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(filename, dpi=300)
    plt.close()