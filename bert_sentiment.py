"""
BERT-based Sentiment Analysis for Bitcoin tweets.
Uses pretrained: nlptown/bert-base-multilingual-uncased-sentiment
Output: sentiment scores 1 (very negative) to 5 (very positive)
"""

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os


def load_bert_model():
    """Load pretrained BERT sentiment model."""
    model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def get_sentiment_score(text: str, tokenizer, model, max_length: int = 128) -> float:
    """
    Get sentiment score (1-5) for a single text.
    Returns average of 1-5 scale as float.
    """
    if pd.isna(text) or not str(text).strip():
        return 3.0  # neutral
    text = str(text)[:512]  # truncate long tweets
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    scores = torch.arange(1, 6, dtype=torch.float32)
    expected = (probs * scores).sum(dim=1).item()
    return round(expected, 4)


def analyze_tweets_sentiment(tweets_path: str = "data/tweets.csv",
                             output_path: str = "data/tweets_with_sentiment.csv") -> pd.DataFrame:
    """
    Load tweets, run BERT sentiment analysis, save annotated dataset.
    """
    df = pd.read_csv(tweets_path)
    if 'tweet' not in df.columns and 'text' in df.columns:
        df['tweet'] = df['text']
    if 'tweet' not in df.columns:
        raise ValueError("CSV must have 'tweet' or 'text' column")
    
    tokenizer, model = load_bert_model()
    sentiments = []
    batch_size = 16
    texts = df['tweet'].tolist()
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors="pt", truncation=True, max_length=128, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        scores_tensor = torch.arange(1, 6, dtype=torch.float32, device=probs.device)
        expected = (probs * scores_tensor).sum(dim=1)
        sentiments.extend([round(x.item(), 4) for x in expected])
    
    df['sentiment_score'] = sentiments
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved sentiment-annotated tweets to {output_path}")
    return df


if __name__ == "__main__":
    analyze_tweets_sentiment()
