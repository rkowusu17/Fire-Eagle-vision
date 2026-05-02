import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error, precision_recall_curve

# Ensure project root is on path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Standardize path loading relative to root
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)

from Model.utils import time_based_split, FEATURE_COLUMNS, TARGET_RESPONSE

def run_evaluation():
    print("=== PHASE B6: Model Evaluation & Interpretability ===")
    
    # 1. Load Data
    print("Loading feature-engineered dataset...")
    df_fire = pd.read_parquet(get_path('data/processed/fire_with_risk_scores.parquet'))
    
    try:
        df_all = pd.read_parquet(get_path('data/features/model_ready.parquet'))
    except FileNotFoundError:
        df_all = None
    
    # 🔴 NEW: Apply full engineering pipeline before split
    # This matches the training flow in the notebook
    from Model.utils import (
        engineer_temporal_features, engineer_geospatial_features,
        engineer_equipment_features, encode_categoricals,
        engineer_historical_features
    )
    
    df_fire = engineer_temporal_features(df_fire)
    df_fire = engineer_geospatial_features(df_fire)
    df_fire = engineer_equipment_features(df_fire)
    df_fire = engineer_historical_features(df_fire, df_all, train_cutoff_year=2023)
    df_fire = encode_categoricals(df_fire)
    
    # Re-apply the time-based split to get the exact X_test and y_test
    X_train, X_test, y_train, y_test = time_based_split(df_fire, df_all=df_all, train_end_year=2023)
    
    # 2. Load the best HDBMS model
    print("\nLoading production response model...")
    best_response_model = joblib.load(get_path('outputs/models/PRODUCTION_response_model.pkl'))
    model_name = type(best_response_model).__name__
    
    # 3. Full Regression Metrics
    print("\nCalculating Full Regression Metrics...")
    y_pred = best_response_model.predict(X_test)
    
    mae   = mean_absolute_error(y_test, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_test, y_pred))
    r2    = r2_score(y_test, y_pred)
    
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")
    
    # Plotting residuals
    os.makedirs(get_path('outputs/plots'), exist_ok=True)
    residuals = y_test - y_pred
    
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.scatter(y_pred, residuals, alpha=0.3, s=5)
    plt.axhline(0, color='red')
    plt.xlabel("Predicted Risk Score")
    plt.ylabel("Residuals")
    plt.title(f"Residual Plot — {model_name}")

    plt.subplot(1, 2, 2)
    plt.scatter(y_test, y_pred, alpha=0.3, s=5)
    plt.plot([0, 10], [0, 10], 'r--')
    plt.xlabel("Actual Risk Score")
    plt.ylabel("Predicted Risk Score")
    plt.title("Predicted vs Actual")
    plt.tight_layout()
    plt.savefig(get_path(f"outputs/plots/{model_name}_eval.png"), dpi=150)
    plt.close()
    print("  - Evaluation plots saved to outputs/plots/")
    
    # 4. SHAP Interpretability
    print("\nGenerating SHAP Interpretability Plots (this may take a moment)...")
    # Taking a smaller sample for SHAP calculation speed
    X_sample = X_test.sample(min(2000, len(X_test)), random_state=42)
    
    try:
        if type(best_response_model).__name__ in ['LinearRegression', 'Ridge']:
            print("  Using LinearExplainer for linear model...")
            explainer = shap.LinearExplainer(best_response_model, X_train)
            shap_values = explainer.shap_values(X_sample)
        else:
            print("  Using TreeExplainer for tree model...")
            explainer = shap.TreeExplainer(best_response_model)
            shap_values = explainer.shap_values(X_sample)
            
        shap.summary_plot(shap_values, X_sample, feature_names=FEATURE_COLUMNS, show=False)
        plt.savefig(get_path("outputs/plots/shap_summary.png"), dpi=150, bbox_inches='tight')
        plt.close()

        shap.summary_plot(shap_values, X_sample, feature_names=FEATURE_COLUMNS, plot_type='bar', show=False)
        plt.savefig(get_path("outputs/plots/shap_importance_bar.png"), dpi=150, bbox_inches='tight')
        plt.close()
        print("  - SHAP plots saved to outputs/plots/")
        
    except Exception as e:
        print(f"  SHAP Explainer failed: {e}")
        if type(best_response_model).__name__ in ['LinearRegression', 'Ridge']:
            print("  Plotting linear coefficients directly instead of SHAP...")
            coefs = pd.Series(best_response_model.coef_, index=FEATURE_COLUMNS).sort_values()
            plt.figure(figsize=(10, 8))
            coefs.plot(kind='barh')
            plt.title("Linear Model Coefficients (Feature Importance)")
            plt.tight_layout()
            plt.savefig(get_path("outputs/plots/linear_coefficients_bar.png"), dpi=150)
            plt.close()
            print("  - Coefficient plot saved to outputs/plots/linear_coefficients_bar.png")
    
    # 5. Risk Threshold Calibration
    print("\nCalibrating High-Risk Threshold...")
    y_prob = (y_pred - y_pred.min()) / (y_pred.max() - y_pred.min())
    y_true_binary = (y_test > 4.5).astype(int)
    
    precision, recall, thresholds = precision_recall_curve(y_true_binary, y_prob)
    
    # Prevent the same IndexError issue we had in HDBMS by slicing correctly
    high_recall_mask = recall[:-1] >= 0.90
    
    if high_recall_mask.any():
        best_threshold_idx = np.argmax(precision[:-1][high_recall_mask])
        best_threshold = thresholds[high_recall_mask][best_threshold_idx]
        
        print(f"  > Calibrated High-Risk Threshold: {best_threshold:.3f} (probability)")
        print(f"     At this threshold - Recall: {recall[:-1][high_recall_mask][best_threshold_idx]:.3f}, "
              f"Precision: {precision[:-1][high_recall_mask][best_threshold_idx]:.3f}")
        
        calibrated_high_threshold = best_threshold * 10
        print(f"     Risk score threshold for HIGH alert: {calibrated_high_threshold:.2f}/10")
    else:
        print("  ! Could not find a threshold that achieves >= 90% recall.")
        
    # 6. Neighbourhood-Level Risk Aggregation
    print("\n=== PHASE B7: Neighbourhood-Level Risk Aggregation ===")
    
    # Check if necessary columns exist for B7
    req_cols = ['neighbourhood_name', 'latitude', 'longitude']
    missing_cols = [c for c in req_cols if c not in df_fire.columns]
    
    if not missing_cols:
        # Clean data before predicting
        clean_df_fire = df_fire.dropna(subset=FEATURE_COLUMNS).copy()
        
        y_pred_all = best_response_model.predict(clean_df_fire[FEATURE_COLUMNS])
        clean_df_fire['predicted_risk'] = y_pred_all

        nbhd_risk_map = clean_df_fire.groupby('neighbourhood_name').agg(
            mean_predicted_risk = ('predicted_risk', 'mean'),
            max_predicted_risk  = ('predicted_risk', 'max'),
            incident_count      = ('predicted_risk', 'count'),
            mean_lat            = ('latitude', 'mean'),
            mean_lon            = ('longitude', 'mean'),
        ).reset_index()

        def classify_risk(score):
            # Using standard 3.33/6.66 boundaries for 0-10 scale
            if score <= 3.33: return 'Low'
            elif score <= 6.66: return 'Medium'
            else: return 'High'

        nbhd_risk_map['risk_status'] = nbhd_risk_map['mean_predicted_risk'].apply(classify_risk)
        
        # Save to processed data for Dashboard map
        nbhd_risk_map.to_csv(get_path('data/processed/neighbourhood_risk_map.csv'), index=False)
        print("  - Final aggregated neighbourhood map saved to data/processed/neighbourhood_risk_map.csv")
        
        print(f"\nTop 5 High-Risk Neighbourhoods:")
        print(nbhd_risk_map.sort_values('mean_predicted_risk', ascending=False).head(5)[['neighbourhood_name', 'mean_predicted_risk', 'risk_status']].to_string(index=False))
    else:
        print(f"  ! Skipping B7. Missing columns in features dataset: {missing_cols}")

if __name__ == "__main__":
    run_evaluation()
