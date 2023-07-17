import numpy as np

N_STORES = 5
N_ITEMS = 25
DAYS = 1230
RANDOM_SEED = 42

TEST_SIZE = 0.2
MODEL_PARAMS = {
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 12,
        'random_state': RANDOM_SEED,
        'n_jobs': -1
    },
    'xgboost': {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'random_state': RANDOM_SEED
    }
}

LAG_FEATURES = [1, 7, 14, 30]
ROLLING_WINDOWS = [7, 14, 30]

PLOT_STYLE = 'seaborn-v0_8'
COLORS = {
    'primary': '#1f77b4',
    'secondary': '#ff7f0e',
    'accent': '#2ca02c'
}
