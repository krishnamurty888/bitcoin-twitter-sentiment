"""
Daily Sentiment Aggregation.
Groups tweets by date and computes average sentiment score per day.
"""

import pandas as pd
import os


def aggregate_daily_sentiment(input_path: str = "data/tweets_with_sentiment.csv",
                              output_path: str = "data/daily_sentiment.csv") -> pd.DataFrame:
    """
    Aggregate tweets by date, compute mean sentiment per day.
    """
    df = pd.read_csv(input_path)
    date_col = 'date' if 'date' in df.columns else 'created_at'
    if date_col not in df.columns:
        raise ValueError(f"Need 'date' or 'created_at' column. Found: {list(df.columns)}")
    
    df[date_col] = pd.to_datetime(df[date_col]).dt.strftime('%Y-%m-%d')
    daily = df.groupby(date_col)['sentiment_score'].agg(['mean', 'std', 'count']).reset_index()
    daily.columns = ['date', 'avg_sentiment', 'sentiment_std', 'tweet_count']
    daily['avg_sentiment'] = daily['avg_sentiment'].round(4)
    daily['sentiment_std'] = daily['sentiment_std'].fillna(0).round(4)
    
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    daily.to_csv(output_path, index=False)
    print(f"Saved daily sentiment to {output_path} ({len(daily)} days)")
    return daily


if __name__ == "__main__":
    aggregate_daily_sentiment()
