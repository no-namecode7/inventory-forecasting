import pandas as pd
from config import TEST_SIZE

def prepare_model_data(df, target_col='demand'):
    """
    Prepare data for machine learning models

    Parameters:
    df (pd.DataFrame): Input data with features

    Returns:
    tuple: X_train, X_test, y_train, y_test, feature_cols
    """
    print("\nPreparing data for modeling...")

    feature_cols = [
        'store_id', 'item_id', 'price', 'day_of_week', 'month',
        'is_weekend', 'is_holiday', 'demand_lag_1', 'demand_lag_7',
        'demand_lag_14', 'demand_lag_30', 'demand_rolling_mean_7',
        'demand_rolling_mean_14', 'demand_rolling_mean_30',
        'demand_rolling_std_7', 'demand_rolling_std_14', 'demand_rolling_std_30',
        'price_change', 'price_vs_avg', 'month_sin', 'month_cos',
        'day_sin', 'day_cos'
    ]

    model_data = df[feature_cols + [target_col]].dropna()

    X = model_data[feature_cols]
    y = model_data[target_col]

    split_date = df['date'].quantile(1 - TEST_SIZE)
    train_mask = df['date'] <= split_date
    test_mask = df['date'] > split_date

    train_indices = model_data.index.intersection(df[train_mask].index)
    test_indices = model_data.index.intersection(df[test_mask].index)

    X_train = X.loc[train_indices]
    X_test = X.loc[test_indices]
    y_train = y.loc[train_indices]
    y_test = y.loc[test_indices]

    print(f"Training set: {X_train.shape[0]:,} samples")
    print(f"Test set: {X_test.shape[0]:,} samples")

    return X_train, X_test, y_train, y_test, feature_cols
