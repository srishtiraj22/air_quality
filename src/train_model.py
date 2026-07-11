import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import cross_val_score, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
import xgboost as xgb
import joblib

# Import local project modules
# Since train_model.py is executed as `python3 src/train_model.py`, we need to make sure python can locate `src/` or import relatively.
# Alternatively, if running from root using `python3 src/train_model.py`, we can import directly.
try:
    import utils
    import preprocessing
except ModuleNotFoundError:
    import sys
    sys.path.append(os.path.abspath(os.path.dirname(__file__)))
    import utils
    import preprocessing

def main():
    print("="*60)
    print("Executing Modular Model Training Pipeline")
    print("="*60)

    # 1. Setup folders
    utils.ensure_directories()

    # 2. Source and prepare data
    raw_url = "https://raw.githubusercontent.com/obulygin/content/refs/heads/main/india_air_pollution/city_day.csv"
    raw_dest = "dataset/city_day.csv"
    clean_dest = "dataset/air_quality.csv"
    
    # Download raw CPCB data if not exists
    utils.download_dataset(raw_url, raw_dest)
    
    print("Processing and cleaning dataset...")
    df_raw = pd.read_csv(raw_dest)
    
    # Drop rows with null target
    df_clean = df_raw.dropna(subset=['AQI']).reset_index(drop=True)
    
    # Preprocess date and weather enrichment
    df_enriched = utils.enrich_weather_data(df_clean)
    
    # Impute missing pollutant values
    df_final = preprocessing.clean_and_impute_pollutants(df_enriched)
    
    # Save prepared dataset
    df_final.to_csv(clean_dest, index=False)
    print(f"Final enriched dataset saved to: {clean_dest}")

    # 3. Features & Target definition
    features = [
        'PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 
        'Benzene', 'Toluene', 'Xylene', 'Temperature', 'Humidity', 'Wind Speed', 'Rainfall'
    ]
    target = 'AQI'

    # Train Test Split
    X_train, X_test, y_train, y_test = preprocessing.prepare_train_test_split(df_final, features, target)
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")

    # 4. Standard Scaler Preprocessing
    scaler = preprocessing.get_fitted_scaler(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the preprocessor
    preprocessor_path = "models/preprocessor.pkl"
    joblib.dump(scaler, preprocessor_path)
    print(f"Saved fitted StandardScaler to: {preprocessor_path}")

    # 5. Model Comparisons
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "XGBoost": xgb.XGBRegressor(random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    }

    comparison_results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2', n_jobs=-1)
        cv_mean = np.mean(cv_scores)
        
        comparison_results[name] = {
            "R2_Score": float(r2),
            "MAE": float(mae),
            "RMSE": float(rmse),
            "CV_R2_Mean": float(cv_mean)
        }
        print(f"  R2: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f} | CV R2: {cv_mean:.4f}")

    # Save comparative metrics to models/model_comparison.csv
    comparison_df = pd.DataFrame(comparison_results).T
    comparison_csv_path = "models/model_comparison.csv"
    comparison_df.to_csv(comparison_csv_path)
    print(f"\nSaved model comparison CSV to: {comparison_csv_path}")

    # 6. Hyperparameter Tuning for XGBoost
    print("\nHyperparameter tuning for XGBoost...")
    xgb_base = xgb.XGBRegressor(random_state=42, n_jobs=-1)
    
    param_distributions = {
        'n_estimators': [100, 200, 300],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }
    
    search = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions=param_distributions,
        n_iter=10,
        scoring='r2',
        cv=5,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    search.fit(X_train_scaled, y_train)
    print("Best XGBoost params:", search.best_params_)
    
    tuned_xgb = search.best_estimator_
    y_pred_tuned = tuned_xgb.predict(X_test_scaled)
    
    tuned_r2 = r2_score(y_test, y_pred_tuned)
    tuned_mae = mean_absolute_error(y_test, y_pred_tuned)
    tuned_rmse = np.sqrt(mean_squared_error(y_test, y_pred_tuned))
    print(f"Tuned XGBoost Test performance: R2: {tuned_r2:.4f} | MAE: {tuned_mae:.2f} | RMSE: {tuned_rmse:.2f}")

    # 7. Select and Save Best Model
    best_model_name = comparison_df['R2_Score'].idxmax()
    best_default_r2 = comparison_df.loc[best_model_name, 'R2_Score']
    
    if tuned_r2 > best_default_r2 or best_model_name == "XGBoost":
        print(f"Selecting Tuned XGBoost as best model (Test R2: {tuned_r2:.4f})")
        best_model = tuned_xgb
        best_r2, best_mae, best_rmse = tuned_r2, tuned_mae, tuned_rmse
        best_cv = search.best_score_
    else:
        print(f"Selecting baseline {best_model_name} as best model (Test R2: {best_default_r2:.4f})")
        best_model = models[best_model_name]
        best_r2 = best_default_r2
        best_mae = comparison_df.loc[best_model_name, 'MAE']
        best_rmse = comparison_df.loc[best_model_name, 'RMSE']
        best_cv = comparison_df.loc[best_model_name, 'CV_R2_Mean']

    model_save_path = "models/aqi_model.pkl"
    joblib.dump(best_model, model_save_path)
    print(f"Serialized best trained model to: {model_save_path}")

    # 8. Save Evaluation JSON
    eval_path = "models/evaluation_results.json"
    evaluation_details = {
        "best_model_name": best_model_name,
        "test_r2": float(best_r2),
        "test_mae": float(best_mae),
        "test_rmse": float(best_rmse),
        "cv_r2_mean": float(best_cv)
    }
    with open(eval_path, "w") as f:
        json.dump(evaluation_details, f, indent=4)
    print(f"Saved evaluation metrics JSON to: {eval_path}")

    # 9. Save Feature Importance Plot
    if hasattr(best_model, 'feature_importances_'):
        print("\nGenerating Feature Importance Plot...")
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importances[indices], y=np.array(features)[indices], palette='viridis')
        plt.title(f'Feature Importances ({best_model_name})', fontsize=14, fontweight='bold')
        plt.xlabel('Relative Importance')
        plt.ylabel('Features')
        plt.tight_layout()
        
        importance_img_path = "assets/images/feature_importance.png"
        plt.savefig(importance_img_path, dpi=150)
        plt.close()
        print(f"Feature importance plot saved to: {importance_img_path}")

    print("\n" + "="*60)
    print("Modular Pipeline Completed Successfully!")
    print("="*60)

if __name__ == "__main__":
    main()
