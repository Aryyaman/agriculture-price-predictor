import pandas as pd
import numpy as np
import os

MARKETS = ['Bangalore', 'Mumbai', 'Chennai', 'Delhi']

def load_real_data(file_path='Price_Agriculture_commodities_Week.csv'):
    """Loads and cleans real historic data from CSV."""
    if not os.path.exists(file_path):
        return None
    
    df = pd.read_csv(file_path)
    # Map columns: Arrival_Date -> Date, Modal Price -> Price
    df['Date'] = pd.to_datetime(df['Arrival_Date'], dayfirst=True)
    df['Price'] = df['Modal Price']
    
    # Sort and add features
    df = df.sort_values('Date').reset_index(drop=True)
    df['Time_Index'] = np.arange(len(df))
    df['Seasonality'] = np.sin(df['Time_Index'] * 2 * np.pi / 50) * 300
    df['Quantity (kg)'] = np.random.randint(500, 2500, size=len(df)) # Simulated quantity
    
    return df

def get_unique_commodities(df):
    """Returns sorted list of unique commodities from the dataframe."""
    if df is None:
        return ['Potato', 'Tomato', 'Onion']
    return sorted(df['Commodity'].unique().tolist())

def get_markets_for_commodity(df, commodity):
    """Returns unique markets for a specific commodity."""
    if df is None:
        return MARKETS
    return sorted(df[df['Commodity'] == commodity]['Market'].unique().tolist())

def generate_historical_data(commodity='Potato', n_samples=200):
    """Generates simulated historical price data with seasonal trend, markets, quantities, and AR(1) momentum."""
    np.random.seed(42)
    base_prices = {'Potato': 1500, 'Tomato': 2000, 'Onion': 1800}
    base = base_prices.get(commodity, 1000)
    market_mults = {'Bangalore': 1.1, 'Mumbai': 1.25, 'Chennai': 1.05, 'Delhi': 1.0}
    time_index = np.arange(n_samples)
    markets = np.random.choice(MARKETS, size=n_samples)
    quantities = np.random.randint(500, 2500, size=n_samples)

    prices = np.zeros(n_samples)
    current_price = base
    for i in range(n_samples):
        seasonality = np.sin(i * 2 * np.pi / 50) * 300
        qty_effect = (1500 - quantities[i]) * 0.1
        mkt_effect = base * (market_mults.get(markets[i], 1.0) - 1.0)
        noise = np.random.normal(0, 50)
        momentum = 0.6 * (current_price - base) if i > 0 else 0
        raw_price = base + seasonality + qty_effect + mkt_effect + momentum + noise
        current_price = max(raw_price, 100)
        prices[i] = current_price

    df = pd.DataFrame({
        'Date': pd.date_range(start='2024-01-01', periods=n_samples, freq='D'),
        'Commodity': commodity,
        'Market': markets,
        'Quantity (kg)': quantities,
        'Time_Index': time_index,
        'Seasonality': np.sin(time_index * 2 * np.pi / 50) * 300,
        'Price': prices
    })

    # Introduce some outliers (market shocks)
    outlier_indices = np.random.choice(n_samples, size=int(0.03 * n_samples), replace=False)
    df.loc[outlier_indices, 'Price'] = (
        df.loc[outlier_indices, 'Price'] * np.random.uniform(1.3, 1.8, size=len(outlier_indices))
    )
    return df


def get_latest_data(commodity, current_df, markets_list=None):
    """Simulates receiving a new realistic data point."""
    if markets_list is None:
        markets_list = MARKETS
    last_date = current_df['Date'].max()
    next_date = last_date + pd.Timedelta(days=1)
    next_time_index = current_df['Time_Index'].max() + 1

    base_prices = {'Potato': 1500, 'Tomato': 2000, 'Onion': 1800}
    base = base_prices.get(commodity, current_df['Price'].mean())
    market_mults = {'Bangalore': 1.1, 'Mumbai': 1.25, 'Chennai': 1.05, 'Delhi': 1.0}

    seasonality = np.sin(next_time_index * 2 * np.pi / 50) * 300
    market = np.random.choice(markets_list)
    quantity = np.random.randint(500, 2500)
    qty_effect = (1500 - quantity) * 0.1
    mkt_effect = base * (market_mults.get(market, 1.0) - 1.0)
    last_price = current_df['Price'].iloc[-1]
    momentum = 0.6 * (last_price - base)
    noise = np.random.normal(0, 50)
    raw_price = base + seasonality + qty_effect + mkt_effect + momentum + noise
    price = max(raw_price, 100)

    new_row = pd.DataFrame({
        'Date': [next_date],
        'Commodity': [commodity],
        'Market': [market],
        'Quantity (kg)': [quantity],
        'Time_Index': [next_time_index],
        'Seasonality': [seasonality],
        'Price': [price]
    })
    return pd.concat([current_df, new_row], ignore_index=True)


def get_feature_columns(markets_list=None):
    """Returns the ordered list of feature columns used during training."""
    if markets_list is None:
        markets_list = MARKETS
    base = ['Time_Index', 'Seasonality', 'Quantity (kg)', 'Price_Lag1', 'Price_Lag7', 'Price_Rolling7']
    market_cols = [f'Market_{m}' for m in markets_list]
    return base + market_cols


def preprocess_data(df, clip_outliers=True, market_filter=None, markets_list=None):
    """Preprocesses data: clips outliers, adds lag/market features, returns X, y."""
    if markets_list is None:
        markets_list = MARKETS
        
    df_processed = df.copy().sort_values('Time_Index').reset_index(drop=True)

    if market_filter and market_filter != 'All Regions':
        df_processed = df_processed[df_processed['Market'] == market_filter]

    if len(df_processed) < 10: # Lowered threshold for specific markets
        return None, None

    if clip_outliers:
        Q1 = df_processed['Price'].quantile(0.25)
        Q3 = df_processed['Price'].quantile(0.75)
        IQR = Q3 - Q1
        df_processed['Price'] = np.clip(df_processed['Price'], Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

    # --- Lag price features (key for accuracy) ---
    df_processed['Price_Lag1'] = df_processed['Price'].shift(1)
    df_processed['Price_Lag7'] = df_processed['Price'].shift(7)
    df_processed['Price_Rolling7'] = df_processed['Price'].shift(1).rolling(7).mean()

    # --- Market one-hot encoding ---
    for market in markets_list:
        df_processed[f'Market_{market}'] = (df_processed['Market'] == market).astype(int)

    # Drop rows with NaN from lag computation
    df_processed = df_processed.dropna().reset_index(drop=True)

    if len(df_processed) == 0:
        return None, None

    feature_cols = get_feature_columns(markets_list)
    X = df_processed[feature_cols]
    y = df_processed['Price']
    return X, y
