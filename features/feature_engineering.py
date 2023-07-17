import pandas as pd
import numpy as np
from config import LAG_FEATURES, ROLLING_WINDOWS

def create_features(df):
    """
    Create advanced features for better model performance

    Parameters:
    df (pd.DataFrame): Input data with basic features

    Returns:
    pd.DataFrame: Data with engineered features
    """
    print("Engineering advanced features...")

    df = df.sort_values(['store_id', 'item_id', 'date']).copy()

    for lag in LAG_FEATURES:
        df[f'demand_lag_{lag}'] = df.groupby(['store_id', 'item_id'])['demand'].shift(lag)

    for window in ROLLING_WINDOWS:
        df[f'demand_rolling_mean_{window}'] = df.groupby(['store_id', 'item_id'])['demand'].transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
        df[f'demand_rolling_std_{window}'] = df.groupby(['store_id', 'item_id'])['demand'].transform(
            lambda x: x.rolling(window, min_periods=1).std()
        )

    df['price_change'] = df.groupby(['store_id', 'item_id'])['price'].pct_change()
    df['price_vs_avg'] = df.groupby('item_id')['price'].transform(
        lambda x: (x - x.mean()) / x.std()
    )

    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

    df = df.fillna(0)

    print(f"Created {df.shape[1]} features total")
    return df

def get_feature_columns():

    return [
        'store_id', 'item_id', 'price', 'day_of_week', 'month',
        'is_weekend', 'is_holiday', 'demand_lag_1', 'demand_lag_7',
        'demand_lag_14', 'demand_lag_30', 'demand_rolling_mean_7',
        'demand_rolling_mean_14', 'demand_rolling_mean_30',
        'demand_rolling_std_7', 'demand_rolling_std_14', 'demand_rolling_std_30',
        'price_change', 'price_vs_avg', 'month_sin', 'month_cos',
        'day_sin', 'day_cos'
    ]
