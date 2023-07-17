import warnings
warnings.filterwarnings('ignore')

from data.data_generator import generate_sample_data
from data.data_loader import load_data
from visualization.eda_visualizer import exploratory_data_analysis
from features.feature_engineering import create_features, get_feature_columns
from models.model_trainer import train_models
from models.model_evaluator import evaluate_models, generate_business_insights
from utils.helpers import prepare_model_data

def main():
    """
    Main execution function - runs the complete project pipeline
    """
    print("Inventory Optimization & Demand Forecasting Project")
    print("=" * 55)

    df = load_data(
        data_source='generate',  # Change to 'csv' or 'excel' for real data
        n_stores=5,
        n_items=25,
        days=730
    )

    exploratory_data_analysis(df)

    df = create_features(df)

    X_train, X_test, y_train, y_test, feature_cols = prepare_model_data(df)

    results, models, feature_importance = train_models(X_train, X_test, y_train, y_test, feature_cols)

    best_model = evaluate_models(results, y_test, feature_importance)
    generate_business_insights(results, best_model, feature_importance)

if __name__ == "__main__":
    main()
