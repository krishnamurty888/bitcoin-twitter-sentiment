"""
LSTM Time-Series Model for Bitcoin Price Movement Prediction.
Input: sliding window of (close price, sentiment) over 30 days
Output: next-day price prediction and direction (up/down)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os
import json


WINDOW_SIZE = 30
EPOCHS = 30
BATCH_SIZE = 32
VAL_SPLIT = 0.2


def create_sequences(X, y, window=WINDOW_SIZE):
    """Create sliding window sequences for LSTM."""
    X_seq, y_seq = [], []
    for i in range(window, len(X)):
        X_seq.append(X[i - window:i])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)


def build_lstm_model(input_shape):
    """Build LSTM model for price prediction."""
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def load_and_prepare_data(csv_path: str = "data/final_dataset.csv"):
    """Load final dataset and prepare for LSTM."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['close', 'avg_sentiment'])
    
    features = df[['close', 'avg_sentiment']].values
    target = df['close'].values
    
    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    features_scaled = scaler_x.fit_transform(features)
    target_scaled = scaler_y.fit_transform(target.reshape(-1, 1)).ravel()
    
    X, y = create_sequences(features_scaled, target_scaled)
    
    return X, y, scaler_x, scaler_y, df


def train_lstm(csv_path: str = "data/final_dataset.csv",
               model_dir: str = "models",
               epochs: int = EPOCHS) -> dict:
    """
    Train LSTM model. Returns metrics and saves model.
    """
    X, y, scaler_x, scaler_y, df = load_and_prepare_data(csv_path)
    
    n = len(X)
    split = int(n * (1 - VAL_SPLIT))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    model = build_lstm_model((X.shape[1], X.shape[2]))
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Predictions and metrics
    y_pred_scaled = model.predict(X_val)
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_actual = scaler_y.inverse_transform(y_val.reshape(-1, 1))
    
    rmse = np.sqrt(np.mean((y_pred - y_actual) ** 2))
    mae = np.mean(np.abs(y_pred - y_actual))
    
    pred_direction = (np.diff(y_pred.ravel()) > 0).astype(int)
    actual_direction = (np.diff(y_actual.ravel()) > 0).astype(int)
    directional_acc = np.mean(pred_direction == actual_direction) if len(pred_direction) > 0 else 0.5
    
    corr = np.corrcoef(y_pred.ravel(), y_actual.ravel())[0, 1] if len(y_pred) > 1 else 0
    
    metrics = {
        'rmse': float(rmse),
        'mae': float(mae),
        'directional_accuracy': float(directional_acc),
        'correlation': float(corr)
    }
    
    os.makedirs(model_dir, exist_ok=True)
    model.save(os.path.join(model_dir, 'lstm_model.keras'))
    
    import pickle
    with open(os.path.join(model_dir, 'scalers.pkl'), 'wb') as f:
        pickle.dump({'scaler_x': scaler_x, 'scaler_y': scaler_y}, f)
    
    with open(os.path.join(model_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    return metrics, history


def predict_next_day(model_path: str = "models/lstm_model.keras",
                     scalers_path: str = "models/scalers.pkl",
                     csv_path: str = "data/final_dataset.csv"):
    """Predict next day Bitcoin price using trained model."""
    import pickle
    from tensorflow.keras.models import load_model

    model = load_model(model_path)
    with open(scalers_path, 'rb') as f:
        scalers = pickle.load(f)
    scaler_x, scaler_y = scalers['scaler_x'], scalers['scaler_y']

    df = pd.read_csv(csv_path).dropna(subset=['close', 'avg_sentiment'])
    if len(df) < WINDOW_SIZE:
        raise ValueError(f"Need at least {WINDOW_SIZE} rows, got {len(df)}")
    features = df[['close', 'avg_sentiment']].values[-WINDOW_SIZE:]
    features_scaled = scaler_x.transform(features)
    X = np.expand_dims(features_scaled, axis=0)
    
    pred_scaled = model.predict(X, verbose=0)
    pred_price = scaler_y.inverse_transform(pred_scaled)[0, 0]
    last_price = df['close'].iloc[-1]
    direction = "UP" if pred_price > last_price else "DOWN"
    return pred_price, last_price, direction
