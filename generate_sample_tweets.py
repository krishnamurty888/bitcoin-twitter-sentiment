"""
Generate sample Bitcoin-related tweets for demo/testing.
In production, use Twitter API or similar to collect real tweets.
"""

import pandas as pd
from datetime import datetime, timedelta
import random
import os

SAMPLE_TWEETS = [
    "Bitcoin is going to the moon! Best investment of my life.",
    "BTC crash incoming, sell everything before it's too late",
    "Just bought more Bitcoin at the dip. Diamond hands",
    "Crypto market is a scam, stay away from Bitcoin",
    "Bitcoin adoption growing in El Salvador. Bullish!",
    "Another day, another Bitcoin pump. Love it!",
    "When lambo? Holding BTC since 2020",
    "Bitcoin dominance increasing. Alt season over?",
    "Fed rate hike might hurt BTC short term",
    "Bitcoin as digital gold - the future is here",
    "Scared of the volatility but still holding",
    "Institutional adoption of Bitcoin accelerating",
    "BTC breaking resistance at 50k. Next stop 100k!",
    "Market crash wiped my portfolio. Never again.",
    "Bitcoin halving in 2024 will push prices higher",
    "Buying the fear. Added more BTC today",
    "Regulation coming for crypto. Bearish for BTC",
    "Bitcoin network hash rate at ATH. Very bullish",
    "Selling my Bitcoin, moving to stablecoins",
    "Long term Bitcoin holder - not selling",
    "ETF approval could change everything for Bitcoin",
    "Another exchange hack. Crypto is not safe",
    "Bitcoin mining going green. Good for adoption",
    "Macro conditions favor Bitcoin as hedge",
    "Technical analysis shows BTC oversold. Buy signal",
    "FUD everywhere. Time to accumulate Bitcoin",
    "Bitcoin correlation with stocks increasing",
    "Lightning network adoption growing. Bullish",
    "Central banks printing money = Bitcoin goes up",
    "Crypto winter is over. Bitcoin leading recovery",
]


def generate_sample_tweets_csv(days: int = 365, tweets_per_day: int = 15) -> pd.DataFrame:
    """Generate sample tweets with dates spanning the given period."""
    end = datetime.now()
    rows = []
    for d in range(days):
        date = (end - timedelta(days=d)).strftime('%Y-%m-%d')
        n = random.randint(5, tweets_per_day)
        for _ in range(n):
            tweet = random.choice(SAMPLE_TWEETS)
            rows.append({'date': date, 'tweet': tweet})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1).reset_index(drop=True)
    os.makedirs('data', exist_ok=True)
    path = os.path.join('data', 'tweets.csv')
    df.to_csv(path, index=False)
    print(f"Generated {len(df)} sample tweets -> {path}")
    return df


if __name__ == "__main__":
    generate_sample_tweets_csv()
