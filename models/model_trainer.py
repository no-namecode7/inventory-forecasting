from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import xgboost as xgb
from config import MODEL_PARAMS

def create_ensemble(models, X_test):
    """
    Create an ensemble prediction by averaging model predictions

    Parameters:
    models: Dictionary of trained models
    X_test: Test features

    Returns:
    np.array: Ensemble predictions
    """
    predictions = []
    for model_name, model in models.items():
        pred = model.predict(X_test)
        predictions.append(pred)

    ensemble_pred = np.mean(predictions, axis=0)
    return ensemble_pred

def train_models(X_train, X_test, y_train, y_test, feature_cols):
    """
    Train multiple models and compare performance, including ensemble
    """
    print("Training machine learning models...")

    models = {}
    results = {}
    feature_importance = {}

    print("Training Random Forest...")
    rf = RandomForestRegressor(**MODEL_PARAMS['random_forest'])
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    models['random_forest'] = rf
    feature_importance['random_forest'] = dict(zip(feature_cols, rf.feature_importances_))

    print("Training XGBoost...")
    xgb_model = xgb.XGBRegressor(**MODEL_PARAMS['xgboost'])
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)

    models['xgboost'] = xgb_model
    feature_importance['xgboost'] = dict(zip(feature_cols, xgb_model.feature_importances_))

    print("Creating ensemble model...")
    ensemble_pred = create_ensemble(models, X_test)

    models_predictions = {
        'Random Forest': rf_pred,
        'XGBoost': xgb_pred,
        'Ensemble (Average)': ensemble_pred
    }

    for model_name, predictions in models_predictions.items():
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        results[model_name] = {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'predictions': predictions
        }

        print(f"\n{model_name} Results:")
        print(f"  MAE: {mae:.2f}")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  R²: {r2:.3f}")

    return results, models, feature_importance
