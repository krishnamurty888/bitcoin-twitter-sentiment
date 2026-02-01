"""
Merge daily sentiment with Bitcoin price data.
Output: final_dataset.csv with date, close, avg_sentiment, and derived features.
"""

import pandas as pd
import os


def merge_sentiment_price(sentiment_path: str = "data/daily_sentiment.csv",
                          price_path: str = "data/bitcoin_price.csv",
                          output_path: str = "data/final_dataset.csv") -> pd.DataFrame:
    """
    Merge daily sentiment with Bitcoin OHLC data on date.
    """
    sent = pd.read_csv(sentiment_path)
    price = pd.read_csv(price_path)
    
    sent['date'] = pd.to_datetime(sent['date']).dt.strftime('%Y-%m-%d')
    price['date'] = pd.to_datetime(price['date']).dt.strftime('%Y-%m-%d')
    
    merged = pd.merge(price, sent[['date', 'avg_sentiment']], on='date', how='inner')
    merged = merged.sort_values('date').reset_index(drop=True)
    
    merged['price_change'] = merged['close'].pct_change()
    merged['price_direction'] = (merged['price_change'] > 0).astype(int)
    
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    merged.to_csv(output_path, index=False)
    print(f"Saved merged dataset to {output_path} ({len(merged)} rows)")
    return merged


if __name__ == "__main__":
    merge_sentiment_price()
