"""
Fetch Bitcoin historical price data from CoinCodex API.
Reference: https://coincodex.com/page/api/
Fallback: yfinance for OHLC data when API is unavailable.
"""

import pandas as pd
import requests
from datetime import datetime, timedelta
import os


def fetch_coincodex_bitcoin(start_date: str, end_date: str, samples: int = 365) -> pd.DataFrame:
    """
    Fetch Bitcoin historical data from CoinCodex API.
    API: https://coincodex.com/api/coincodex/get_coin_history/[symbol]/[start_date]/[end_date]/[samples]
    """
    url = f"https://coincodex.com/api/coincodex/get_coin_history/bitcoin/{start_date}/{end_date}/{samples}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Parse response - format: {symbol: [[timestamp, price, volume], ...]}
        records = []
        for symbol, history in data.items():
            for entry in history:
                ts, price, volume = entry[0], entry[1], entry[2] if len(entry) > 2 else 0
                dt = datetime.fromtimestamp(ts / 1000 if ts > 1e12 else ts)
                records.append({
                    'date': dt.strftime('%Y-%m-%d'),
                    'open': price,
                    'high': price,
                    'low': price,
                    'close': price,
                    'volume': volume
                })
        
        df = pd.DataFrame(records)
        if not df.empty:
            df = df.groupby('date').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).reset_index()
        return df
    except Exception as e:
        print(f"CoinCodex API error: {e}")
        return pd.DataFrame()


def fetch_yfinance_bitcoin(days: int = 365) -> pd.DataFrame:
    """Fallback: Fetch Bitcoin OHLC data using yfinance."""
    try:
        import yfinance as yf
        btc = yf.Ticker("BTC-USD")
        df = btc.history(period=f"{days}d")
        df = df.reset_index()
        df['date'] = df['Date'].dt.strftime('%Y-%m-%d')
        df = df[['date', 'Open', 'High', 'Low', 'Close', 'Volume']]
        df.columns = ['date', 'open', 'high', 'low', 'close', 'volume']
        return df
    except Exception as e:
        print(f"yfinance error: {e}")
        return pd.DataFrame()


def generate_sample_bitcoin_data(days: int = 365) -> pd.DataFrame:
    """Generate sample Bitcoin-like price data for offline/demo use."""
    import numpy as np
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    base_price = 40000
    returns = np.random.normal(0.002, 0.03, days)
    prices = base_price * np.exp(np.cumsum(returns))
    
    df = pd.DataFrame({
        'date': [d.strftime('%Y-%m-%d') for d in dates],
        'open': prices,
        'high': prices * (1 + np.abs(np.random.normal(0, 0.02, days))),
        'low': prices * (1 - np.abs(np.random.normal(0, 0.02, days))),
        'close': prices * (1 + np.random.normal(0, 0.01, days)),
        'volume': np.random.uniform(1e9, 5e10, days).astype(int)
    })
    df['high'] = df[['open', 'high', 'close']].max(axis=1)
    df['low'] = df[['open', 'low', 'close']].min(axis=1)
    return df


def get_bitcoin_price_data(days: int = 365) -> pd.DataFrame:
    """
    Main function: Fetch Bitcoin data.
    Primary: yfinance (reliable OHLC). Fallback: CoinCodex API, then sample.
    CoinCodex reference: https://coincodex.com/
    """
    df = fetch_yfinance_bitcoin(days)
    if df.empty:
        end = datetime.now()
        start = end - timedelta(days=days)
        df = fetch_coincodex_bitcoin(
            start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d'), min(days, 365)
        )
    if df.empty:
        print("Using sample Bitcoin data (API unavailable)")
        df = generate_sample_bitcoin_data(days)
    
    os.makedirs('data', exist_ok=True)
    path = os.path.join('data', 'bitcoin_price.csv')
    df.to_csv(path, index=False)
    print(f"Saved Bitcoin price data to {path} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    get_bitcoin_price_data(365)
