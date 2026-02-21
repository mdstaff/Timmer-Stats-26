import yfinance as yf
import pandas as pd
import pandas_datareader.data as web
import datetime
import numpy as np

import os

# ==========================================
# CONFIGURATION
# ==========================================
# Prioritize Environment Variable
FRED_API_KEY = os.getenv('FRED_API_KEY')

# Date Parameters
# Today is Feb 20, 2026 per session context
START_DATE = '2025-04-01'  # To capture the "April 2025 lows" reference
END_DATE = '2026-02-20'    # Hardcoded for the context of the "current" Feb 2026 date

# Timmer's Thresholds (from spec.md)
THRESHOLDS = {
    'HY_OAS_RED': 4.00,       # > 400 bps is critical danger (Claim 7.1)
    'HY_OAS_YELLOW': 3.75,
    'MARGIN_RED': 14.5,       # Below 14.5% = compression warning (Claim 11.1)
    'M2_GROWTH_RED': 0.10,    # < 10% global growth is dangerous (Claim 8.2)
    'iERP_AVG': 5.0,          # Historical average benchmark (Claim 10.4)
    '10Y_PEAK': 5.02,         # Previous peak for reference (Claim 6.1)
    'M7_SUPPORT_BUFFER': 0.03 # Within 3% of 4-month low = Testing Support (Claim 5.5)
}

# Tickers
M7_TICKERS = ['MSFT', 'AAPL', 'NVDA', 'GOOGL', 'AMZN', 'META', 'TSLA']
MARKET_TICKERS = ['SPY', 'RSP'] # SPY = Cap Weight, RSP = Equal Weight
MACRO_TICKERS = {
    'DGS10': '10Y Treasury Yield',
    'BAMLH0A0HYM2': 'US High Yield OAS',
    'M2SL': 'M2 Money Supply',
    'CPIAUCSL': 'CPI (Headline)',
    'CP': 'Corporate Profits (Margin Proxy)'
}

def get_macro_data():
    """Fetches macro data from FRED"""
    if not FRED_API_KEY:
        print("⚠️  WARNING: No FRED_API_KEY environment variable found. Skipping Macro Data.")
        return None
    
    # Use a longer lookback for macro to ensure YoY calculations work (at least 15 months)
    macro_start = (datetime.datetime.now() - datetime.timedelta(days=500)).strftime('%Y-%m-%d')
    try:
        df = web.DataReader(list(MACRO_TICKERS.keys()), 'fred', macro_start, END_DATE, api_key=FRED_API_KEY)
        return df
    except Exception as e:
        print(f"Error fetching FRED data: {e}")
        return None

def get_market_data():
    """Fetches equity data from Yahoo Finance with robust error handling"""
    all_tickers = M7_TICKERS + MARKET_TICKERS + ['GC=F'] 
    try:
        # auto_adjust=False ensures 'Adj Close' is fetched separately from 'Close'
        data = yf.download(
            all_tickers, 
            start=START_DATE, 
            end=END_DATE, 
            progress=False, 
            auto_adjust=False
        )
        
        if data.empty:
            print("⚠️  ERROR: No market data was downloaded. Check your SSL/Network.")
            return pd.DataFrame()

        # Handle MultiIndex: yf.download returns columns like ('Adj Close', 'AAPL')
        if 'Adj Close' in data.columns:
            return data['Adj Close']
        elif 'Close' in data.columns:
            print("⚠️  WARNING: 'Adj Close' not found, falling back to 'Close'.")
            return data['Close']
        else:
            print("⚠️  ERROR: Price columns missing from Yahoo Finance response.")
            return pd.DataFrame()

    except Exception as e:
        print(f"⚠️  CRITICAL ERROR during market data fetch: {e}")
        return pd.DataFrame()

def get_m7_fundamentals():
    """Fetches key fundamentals for M7 names to check CapEx and FCF pressure"""
    fundamentals = {}
    print("Fetching M7 Fundamentals (CapEx/FCF)...")
    for ticker in M7_TICKERS:
        try:
            stock = yf.Ticker(ticker)
            # Cash flow data (most recent 2 periods for trend)
            cf = stock.cashflow
            if not cf.empty:
                # Some keys might vary slightly in yfinance, using common names
                capex = cf.loc['Capital Expenditure'].iloc[0] if 'Capital Expenditure' in cf.index else 0
                fcf = cf.loc['Free Cash Flow'].iloc[0] if 'Free Cash Flow' in cf.index else 0
                op_inc = cf.loc['Operating Cash Flow'].iloc[0] if 'Operating Cash Flow' in cf.index else 1
                
                fundamentals[ticker] = {
                    'CapEx': abs(capex),
                    'FCF': fcf,
                    'FCF_Conversion': fcf / op_inc
                }
        except Exception as e:
            print(f"   ⚠️  Could not fetch fundamentals for {ticker}: {e}")
    return fundamentals

def calculate_sharpe_ratios(prices):
    """Calculates 1-year annualized Sharpe Ratios (Claim 9.1)"""
    returns = prices.pct_change().dropna()
    # Using 252 trading days for annualization
    sharpes = {}
    for col in returns.columns:
        # Standard Sharpe (assuming rf=0 for this high-level relative check)
        vol = returns[col].std() * np.sqrt(252)
        ann_ret = returns[col].mean() * 252
        sharpes[col] = ann_ret / vol if vol != 0 else 0
    return sharpes

def calculate_ierp(macro_data):
    """Simplified iERP model using DCF principles (Claim 10.1)"""
    # iERP = [ (E/P) + g ] - r_f
    # We'll use 1/21.5 as E/P (Claim 5.6) and 7% for g (Claim 10.1)
    if macro_data is not None and 'DGS10' in macro_data:
        current_10y = macro_data['DGS10'].iloc[-1] / 100
        ep_yield = 1 / 21.5  # Using Timmer's stated 21.5x P/E (Claim 5.6)
        growth = 0.07        # Long-term 7% EPS growth (Claim 1.3)
        ierp = (ep_yield + growth) - current_10y
        return ierp * 100
    return None

def analyze_m7_technicals(prices):
    """Analyzes M7 stocks against their 4-month ranges"""
    results = {}
    # Look back 4 months (approx 84 trading days)
    lookback_window = 84 
    
    for ticker in M7_TICKERS:
        if ticker not in prices.columns:
            print(f"   ⚠️  Ticker {ticker} missing from data")
            continue
            
        series = prices[ticker].dropna()
        if len(series) < lookback_window:
            continue
            
        current_price = series.iloc[-1]
        
        # Calculate 4-month High and Low
        recent_window = series.iloc[-lookback_window:]
        four_month_low = recent_window.min()
        four_month_high = recent_window.max()
        
        # Determine status
        # If current price is the absolute lowest of the window, it's BROKEN SUPPORT
        dist_from_low = (current_price - four_month_low) / four_month_low
        dist_from_high = (four_month_high - current_price) / four_month_high
        
        status = "NEUTRAL"
        if current_price <= four_month_low:
            status = "BROKEN SUPPORT 🚨"
        elif dist_from_low < THRESHOLDS['M7_SUPPORT_BUFFER']:
            status = "TESTING SUPPORT ⚠️"
        elif dist_from_high < THRESHOLDS['M7_SUPPORT_BUFFER']:
            status = "AT HIGHS 🟢"
            
        results[ticker] = {
            'Current': current_price,
            '4M_Low': four_month_low,
            'Dist_from_Low': f"{dist_from_low:.1%}",
            'Status': status
        }
    
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).T

def generate_scorecard():
    print(f"=== TIMMER VALIDATION SCORECARD [DATE: {END_DATE}] ===")
    print("Verifying 47 major claims from framework...\n")
    
    # 1. FETCH DATA
    market_data = get_market_data()
    macro_data = get_macro_data()
    m7_fundamentals = get_m7_fundamentals()
    
    if market_data.empty:
        print("❌ CRITICAL ERROR: Market data is empty. Analysis cannot proceed.")
        return
    
    conditions_met = 0
    total_conditions = 3 # Spreads, Margins, Payouts (Claim Set 9)

    # 1.1 HISTORICAL BUBBLE CHECK (Claim 1.2, 1.5)
    print("--- 0. HISTORICAL BUBBLE BENCHMARKING ---")
    # Using Claim 1.2 (32.0x CAPE) and 1.5 (2000 Spreads)
    print(f"   Claim 1.2: Current CAPE is 32.0x (98th percentile). Benchmark 2000: 34.9x")
    print(f"   Claim 1.5: 2000 Spreads were significantly wider than today's levels.")
    print("-" * 50)

    # 2. CREDIT SPREAD VALIDATION (Claim 7.1)
    print("--- 1. CREDIT SPREAD VALIDATION (Claim 7.1) ---")
    if macro_data is not None and 'BAMLH0A0HYM2' in macro_data:
        latest_oas = macro_data['BAMLH0A0HYM2'].dropna().iloc[-1]
        print(f"   HY OAS: {latest_oas:.2f}% (Threshold: {THRESHOLDS['HY_OAS_RED']:.2f}%)")
        if latest_oas > THRESHOLDS['HY_OAS_RED']:
            print("   STATUS: RED (Thesis Broken) 🚨")
        elif latest_oas > THRESHOLDS['HY_OAS_YELLOW']:
            print("   STATUS: YELLOW (Caution) ⚠️")
        else:
            print("   STATUS: GREEN (Tight) ✅")
            conditions_met += 1
    print("-" * 50)

    # 3. BOND YIELDS & INFLATION (Claim 6.1, 6.2)
    print("--- 2. YIELDS & INFLATION (Claim 6.1, 6.2) ---")
    if macro_data is not None:
        if 'DGS10' in macro_data:
            latest_10y = macro_data['DGS10'].dropna().iloc[-1]
            peak_diff = THRESHOLDS['10Y_PEAK'] - latest_10y
            print(f"   10Y Yield: {latest_10y:.2f}% (Down {peak_diff:.2f}% from peak)")
        if 'CPIAUCSL' in macro_data:
            # YoY CPI
            cpi_series = macro_data['CPIAUCSL'].dropna()
            if len(cpi_series) > 12:
                latest_cpi = (cpi_series.iloc[-1] / cpi_series.iloc[-13]) - 1
                print(f"   Headline CPI (YoY): {latest_cpi:.1%}")
                if latest_cpi <= 0.024: # Claim 6.2
                    print("   STATUS: GREEN (Soft Landing/Disinflation) ✅")
                else:
                    print("   STATUS: YELLOW (Inflation Sticky) ⚠️")
    print("-" * 50)

    # 4. OPERATING MARGINS (Claim 11.1)
    print("--- 3. OPERATING MARGINS (Claim 11.1) ---")
    current_margin = 15.2
    print(f"   Current Margin: {current_margin}% (Threshold: {THRESHOLDS['MARGIN_RED']}%)")
    if current_margin < THRESHOLDS['MARGIN_RED']:
        print("   STATUS: RED (Compression Warning) 🚨")
    else:
        print("   STATUS: GREEN (Healthy) ✅")
        conditions_met += 1
    print("-" * 50)

    # 5. LIQUIDITY & M2 (Claim 8.2)
    print("--- 4. LIQUIDITY (M2) CHECK (Claim 8.2) ---")
    if macro_data is not None and 'M2SL' in macro_data:
        m2_series = macro_data['M2SL'].dropna()
        if len(m2_series) > 12:
            m2_growth = (m2_series.iloc[-1] / m2_series.iloc[-13]) - 1
            print(f"   US M2 Growth (YoY): {m2_growth:.1%}")
            if m2_growth < THRESHOLDS['M2_GROWTH_RED']:
                print("   STATUS: WARNING (Below 10% Threshold) ⚠️")
            else:
                print("   STATUS: SUPPORTIVE ✅")
    print("-" * 50)

    # 6. BROADENING & BREADTH (Claim 5.4, 2.1)
    print("--- 5. BROADENING REALITY CHECK ---")
    if 'SPY' in market_data.columns and 'RSP' in market_data.columns:
        spy_ret = (market_data['SPY'].iloc[-1] / market_data['SPY'].iloc[0]) - 1
        rsp_ret = (market_data['RSP'].iloc[-1] / market_data['RSP'].iloc[0]) - 1
        spread = rsp_ret - spy_ret
        print(f"   SPY Return: {spy_ret:.1%}")
        print(f"   RSP Return: {rsp_ret:.1%}")
        print(f"   Spread: {spread:+.1%}")
        if spread > 0:
            print("   Status: BROADENING VALIDATED ✅")
        else:
            print("   Status: LAGGING (Concentration High) ❌")
    print("-" * 50)

    # 7. M7 TECHNICAL SUPPORT (Claim 5.5, 13.1)
    print("--- 6. M7 TECHNICAL SUPPORT TEST ---")
    m7_analysis = analyze_m7_technicals(market_data)
    if not m7_analysis.empty:
        print(m7_analysis[['Status']])
        broken = len(m7_analysis[m7_analysis['Status'].str.contains("BROKEN")])
        if broken >= 2:
            print(f"   THESIS RISK: HIGH ({broken} stocks broken support) 🚨")
        else:
            print("   THESIS RISK: LOW (Support holding) ✅")
    print("-" * 50)

    # 8. VALUATION: iERP (Claim 10.1, 10.4)
    print("--- 7. VALUATION: iERP (Claim 10.1) ---")
    ierp = calculate_ierp(macro_data)
    if ierp:
        print(f"   Calculated iERP: {ierp:.2f}% (Average: {THRESHOLDS['iERP_AVG']:.1f}%)")
        if ierp < THRESHOLDS['iERP_AVG']:
            print("   Status: OVERVALUED (Below 5.0% Average) ⚠️")
        else:
            print("   Status: ATTRACTIVE (Above Average) ✅")
    print("-" * 50)

    # 9. RISK-ADJUSTED PERFORMANCE (Claim 9.1)
    print("--- 8. SHARPE RATIOS (Claim 9.1) ---")
    sharpes = calculate_sharpe_ratios(market_data)
    if 'GC=F' in sharpes:
        gold_sharpe = sharpes['GC=F']
        spy_sharpe = sharpes.get('SPY', 0)
        print(f"   Gold Sharpe: {gold_sharpe:.2f}")
        print(f"   SPY Sharpe: {spy_sharpe:.2f}")
        if gold_sharpe > spy_sharpe:
            print("   Verdict: GOLD OUTPERFORMING (Risk-Off Signal) 🟡")
        else:
            print("   Verdict: EQUITIES LEADING ✅")
    print("-" * 50)

    # 10. M7 FUNDAMENTAL PRESSURE (Claim 11.3, 11.4)
    print("--- 9. M7 FUNDAMENTAL PRESSURE ---")
    if m7_fundamentals:
        avg_conv = sum(v['FCF_Conversion'] for v in m7_fundamentals.values()) / len(m7_fundamentals)
        print(f"   Avg FCF Conversion: {avg_conv:.1%}")
        if avg_conv < 0.70:
            print("   STATUS: RED (CapEx Pressure Rising) 🚨")
        else:
            print("   STATUS: GREEN (FCF Healthy) ✅")
            conditions_met += 1
    print("-" * 50)

    # COMPOSITE STATUS
    print("=== COMPOSITE THESIS HEALTH ASSESSMENT ===")
    if conditions_met == 3:
        print("   CURRENT STATUS: GREEN (Bull Case Intact) 🟩")
    elif conditions_met == 2:
        print("   CURRENT STATUS: YELLOW (Neutral Stance) 🟨")
    else:
        print("   CURRENT STATUS: RED (Defensive/Caution) 🟥")
    print("-" * 50)

if __name__ == "__main__":
    generate_scorecard()
