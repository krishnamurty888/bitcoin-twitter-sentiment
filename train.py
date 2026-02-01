"""
Full pipeline: Data fetch -> BERT sentiment -> Aggregate -> Merge -> Train LSTM.
Run this script to generate all data and train the model.
"""

import os
import sys

# Run from project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def run_pipeline():
    # 1. Generate sample tweets if not exists
    tweets_path = "data/tweets.csv"
    if not os.path.exists(tweets_path):
        print("Generating sample tweets...")
        from generate_sample_tweets import generate_sample_tweets_csv
        generate_sample_tweets_csv()
    
    # 2. Fetch Bitcoin price data
    print("\nFetching Bitcoin price data...")
    from fetch_bitcoin_data import get_bitcoin_price_data
    get_bitcoin_price_data(365)
    
    # 3. BERT sentiment analysis
    print("\nRunning BERT sentiment analysis...")
    from bert_sentiment import analyze_tweets_sentiment
    analyze_tweets_sentiment()
    
    # 4. Daily sentiment aggregation
    print("\nAggregating daily sentiment...")
    from sentiment_aggregation import aggregate_daily_sentiment
    
    aggregate_daily_sentiment()
    
    # 5. Merge data
    print("\nMerging sentiment with price data...")
    from merge_data import merge_sentiment_price
    merge_sentiment_price()
    
    # 6. Train LSTM
    print("\nTraining LSTM model...")
    from lstm_model import train_lstm
    metrics, history = train_lstm(epochs=30)
    
    print("\n" + "="*50)
    print("Pipeline complete! Model metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print("="*50)
    return metrics, history


if __name__ == "__main__":
    run_pipeline()
