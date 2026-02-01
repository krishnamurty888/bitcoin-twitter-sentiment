# Bitcoin Price Movement Prediction Using Twitter Sentiment Analysis

**BERT + LSTM Deep Learning Framework for Sentiment-Driven Financial Forecasting**

This project presents an end-to-end pipeline that predicts Bitcoin price movement by integrating Twitter sentiment analysis with historical price data. It uses a pretrained BERT model for sentiment extraction, daily sentiment aggregation, and an LSTM for time-series prediction.

## System Architecture

```
Twitter Tweets → BERT Sentiment → Daily Aggregation → Merge with Price → LSTM → Prediction
```

## Dataset Sources

- **Twitter Data**: Sample Bitcoin-related tweets (use Twitter API for production)
- **Bitcoin Price**: [CoinCodex](https://coincodex.com/) + yfinance fallback

## Folder Structure

```
bitcoin-twitter-sentiment/
├── data/
│   ├── tweets.csv
│   ├── bitcoin_price.csv
│   ├── tweets_with_sentiment.csv
│   ├── daily_sentiment.csv
│   └── final_dataset.csv
├── models/
│   ├── lstm_model.keras
│   ├── scalers.pkl
│   └── metrics.json
├── bert_sentiment.py
├── sentiment_aggregation.py
├── merge_data.py
├── lstm_model.py
├── fetch_bitcoin_data.py
├── generate_sample_tweets.py
├── train.py
├── app.py
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Full Pipeline (Generate Data + Train Model)

```bash
python train.py
```

This will:
- Generate sample tweets (or use existing `data/tweets.csv`)
- Fetch Bitcoin price data from CoinCodex/yfinance
- Run BERT sentiment analysis
- Aggregate daily sentiment
- Merge with price data
- Train the LSTM model

### 3. Launch Web UI

```bash
streamlit run app.py
```

## UI Features

- **Buy / Sell Dashboard**: Get BUY, SELL, or HOLD recommendation based on:
  - Recent 7-day and 30-day sentiment
  - Price trend and crash detection
  - LSTM predicted direction
- **Ask About Bitcoin**: Type questions like "Should I buy Bitcoin?" for sentiment-based advice
- **Price & Sentiment Charts**: Interactive plots
- **Model Metrics**: RMSE, MAE, Directional Accuracy, Correlation

## Module Overview

| Module | Description |
|--------|-------------|
| `bert_sentiment.py` | BERT (nlptown/bert-base-multilingual-uncased-sentiment) for 1–5 sentiment scores |
| `sentiment_aggregation.py` | Daily average sentiment per date |
| `merge_data.py` | Merge sentiment with Bitcoin OHLC data |
| `lstm_model.py` | LSTM with 30-day window, predicts next-day price |
| `fetch_bitcoin_data.py` | CoinCodex API + yfinance for Bitcoin prices |

## Evaluation Metrics

- **RMSE** (Root Mean Square Error)
- **MAE** (Mean Absolute Error)
- **Directional Accuracy** (Up/Down movement)
- **Correlation** (Predicted vs actual)

Target accuracy is ~60% for realistic academic evaluation.

## Disclaimer

For **academic and demonstration purposes only**. Not financial advice. Cryptocurrency markets are highly volatile and unpredictable.

## License

Educational use. Bitcoin price data referenced from [CoinCodex](https://coincodex.com/).
