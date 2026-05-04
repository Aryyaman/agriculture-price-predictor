import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from data_processor import MARKETS, get_feature_columns


def calculate_accuracy(y_true, y_pred, threshold=0.10):
    """Considers a prediction accurate if within threshold% of true value."""
    abs_pct_err = np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))
    return np.mean(abs_pct_err <= threshold) * 100


def train_models(X, y, test_size=0.20, models_to_train=['XGBoost', 'Random Forest', 'SVR (RBF)']):
    from sklearn.preprocessing import StandardScaler
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, shuffle=False)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}
    trained_models = {}
    predictions = {}

    if 'SVR (RBF)' in models_to_train:
        # Tuned: high C captures price variance; scale gamma adapts to feature std
        svr = SVR(kernel='rbf', C=5000, gamma='scale', epsilon=30)
        svr.fit(X_train_scaled, y_train)
        preds = svr.predict(X_test_scaled)
        trained_models['SVR (RBF)'] = svr
        predictions['SVR (RBF)'] = preds
        results['SVR (RBF)'] = {
            'MAE': mean_absolute_error(y_test, preds),
            'RMSE': np.sqrt(mean_squared_error(y_test, preds)),
            'MSE': mean_squared_error(y_test, preds),
            'R²': r2_score(y_test, preds),
            'Accuracy': calculate_accuracy(y_test, preds)
        }

    if 'Random Forest' in models_to_train:
        rf = RandomForestRegressor(n_estimators=300, max_depth=20, min_samples_leaf=2,
                                   max_features='sqrt', random_state=42, n_jobs=-1)
        rf.fit(X_train_scaled, y_train)
        preds = rf.predict(X_test_scaled)
        trained_models['Random Forest'] = rf
        predictions['Random Forest'] = preds
        results['Random Forest'] = {
            'MAE': mean_absolute_error(y_test, preds),
            'RMSE': np.sqrt(mean_squared_error(y_test, preds)),
            'MSE': mean_squared_error(y_test, preds),
            'R²': r2_score(y_test, preds),
            'Accuracy': calculate_accuracy(y_test, preds)
        }

    if 'XGBoost' in models_to_train:
        xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6,
                           subsample=0.8, colsample_bytree=0.8,
                           random_state=42, verbosity=0)
        xgb.fit(X_train_scaled, y_train)
        preds = xgb.predict(X_test_scaled)
        trained_models['XGBoost'] = xgb
        predictions['XGBoost'] = preds
        results['XGBoost'] = {
            'MAE': mean_absolute_error(y_test, preds),
            'RMSE': np.sqrt(mean_squared_error(y_test, preds)),
            'MSE': mean_squared_error(y_test, preds),
            'R²': r2_score(y_test, preds),
            'Accuracy': calculate_accuracy(y_test, preds)
        }

    metrics_df = pd.DataFrame(results).T.reset_index().rename(columns={'index': 'Model'})
    return metrics_df, trained_models, predictions, y_test.values, X_test.index.tolist(), scaler


def forecast_future(trained_models, scaler, last_time_index, last_prices, last_market, markets_list=None, steps=1):
    """Generates future predictions using lag features consistent with training."""
    if markets_list is None:
        markets_list = MARKETS
        
    future_time_indices = np.arange(last_time_index + 1, last_time_index + 1 + steps)
    future_seasonalities = np.sin(future_time_indices * 2 * np.pi / 50) * 300

    prices_arr = np.array(last_prices)
    price_lag1 = prices_arr[-1]
    price_lag7 = prices_arr[-7] if len(prices_arr) >= 7 else prices_arr[0]
    price_rolling7 = float(np.mean(prices_arr[-7:])) if len(prices_arr) >= 7 else float(np.mean(prices_arr))

    # Market one-hot (use last known market)
    market_enc = {f'Market_{m}': int(m == last_market) for m in markets_list}

    X_future = pd.DataFrame({
        'Time_Index': future_time_indices,
        'Seasonality': future_seasonalities,
        'Quantity (kg)': np.random.randint(1000, 2000, size=steps),
        'Price_Lag1': [price_lag1] * steps,
        'Price_Lag7': [price_lag7] * steps,
        'Price_Rolling7': [price_rolling7] * steps,
        **{k: [v] * steps for k, v in market_enc.items()}
    })

    # Ensure column order matches training
    feature_cols = get_feature_columns(markets_list)
    X_future = X_future[feature_cols]
    X_future_scaled = scaler.transform(X_future)

    forecasts = {}
    for name, model in trained_models.items():
        forecasts[name] = model.predict(X_future_scaled)

    return forecasts, future_time_indices
