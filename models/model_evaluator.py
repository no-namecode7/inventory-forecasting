import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_models(results, y_test, feature_importance):
    """
    Create visualizations of model results

    Parameters:
    results: Dictionary with model results
    y_test: Actual test values
    feature_importance: Dictionary with feature importance for each model

    Returns:
    str: Name of the best performing model
    """

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Model Performance Analysis', fontsize=16)

    models = list(results.keys())
    mae_scores = [results[model]['MAE'] for model in models]
    rmse_scores = [results[model]['RMSE'] for model in models]

    x = np.arange(len(models))
    width = 0.35

    axes[0, 0].bar(x - width/2, mae_scores, width, label='MAE', alpha=0.8, color='skyblue')
    axes[0, 0].bar(x + width/2, rmse_scores, width, label='RMSE', alpha=0.8, color='lightcoral')
    axes[0, 0].set_xlabel('Models')
    axes[0, 0].set_ylabel('Error')
    axes[0, 0].set_title('Model Performance Comparison')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(models)
    axes[0, 0].legend()

    best_model = min(results.keys(), key=lambda k: results[k]['MAE'])
    best_predictions = results[best_model]['predictions']

    sample_indices = np.random.choice(len(y_test), min(200, len(y_test)), replace=False)
    sample_actual = y_test.iloc[sample_indices]
    sample_pred = best_predictions[sample_indices]

    axes[0, 1].scatter(sample_actual, sample_pred, alpha=0.6, color='navy')
    axes[0, 1].plot([sample_actual.min(), sample_actual.max()],
                   [sample_actual.min(), sample_actual.max()], 'r--', lw=2)
    axes[0, 1].set_xlabel('Actual Demand')
    axes[0, 1].set_ylabel('Predicted Demand')
    axes[0, 1].set_title(f'{best_model}: Predicted vs Actual')

    residuals = sample_actual - sample_pred
    axes[1, 0].scatter(sample_pred, residuals, alpha=0.6, color='green')
    axes[1, 0].axhline(y=0, color='red', linestyle='--')
    axes[1, 0].set_xlabel('Predicted Demand')
    axes[1, 0].set_ylabel('Residuals')
    axes[1, 0].set_title('Residual Analysis')

    if 'random_forest' in feature_importance:
        importance = feature_importance['random_forest']
        top_features = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10])

        axes[1, 1].barh(list(top_features.keys()), list(top_features.values()), color='orange', alpha=0.8)
        axes[1, 1].set_xlabel('Importance')
        axes[1, 1].set_title('Top 10 Feature Importances (Random Forest)')

    plt.tight_layout()
    plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()

    return best_model

def generate_business_insights(results, best_model, feature_importance):
    """
    Generate actionable business insights

    Parameters:
    results: Dictionary with model results
    best_model: Name of the best performing model
    feature_importance: Dictionary with feature importance for each model
    """
    print(f"\nBusiness Insights")
    print("=" * 20)

    best_mae = results[best_model]['MAE']
    best_r2 = results[best_model]['R2']

    print(f"Best Performing Model: {best_model}")
    print(f"   • Mean Absolute Error: {best_mae:.2f} units")
    print(f"   • Model explains {best_r2*100:.1f}% of demand variance")
    print(f"   • On average, predictions are within ±{best_mae:.0f} units of actual demand")

    print(f"\nModel Insights:")
    if 'random_forest' in feature_importance:
        top_3_features = list(dict(sorted(feature_importance['random_forest'].items(),
                                        key=lambda x: x[1], reverse=True)).keys())[:3]
        print(f"   • Top demand drivers: {', '.join(top_3_features)}")
