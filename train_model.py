import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Models to compare
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
import xgboost as xgb
import joblib

def main():
    print("="*60)
    print("Starting Model Training and Evaluation Pipeline")
    print("="*60)

    # 1. Load Data
    data_path = "dataset/air_quality.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run dataset prep first.")
        
    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns.")

    # 2. Define Features and Target
    features = [
        'PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 
        'Benzene', 'Toluene', 'Xylene', 'Temperature', 'Humidity', 'Wind Speed', 'Rainfall'
    ]
    target = 'AQI'

    X = df[features]
    y = df[target]

    # 3. Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")

    # 4. Compare Multiple Models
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
        # Create pipeline with scaling
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', model)
        ])
        
        # Fit model
        pipeline.fit(X_train, y_train)
        
        # Predictions
        y_pred = pipeline.predict(X_test)
        
        # Evaluate
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        # Cross-validation R2 (on training set for fair validation)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='r2', n_jobs=-1)
        cv_mean = np.mean(cv_scores)
        
        comparison_results[name] = {
            "R2_Score": float(r2),
            "MAE": float(mae),
            "RMSE": float(rmse),
            "CV_R2_Mean": float(cv_mean)
        }
        
        print(f"  R2: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f} | CV R2: {cv_mean:.4f}")

    # 5. Display comparison table
    comparison_df = pd.DataFrame(comparison_results).T
    print("\n" + "="*40 + " MODEL COMPARISON TABLE " + "="*40)
    print(comparison_df.to_string())
    print("="*104)

    # Save metrics JSON for Streamlit usage
    metrics_path = "images/model_comparison.json"
    with open(metrics_path, "w") as f:
        json.dump(comparison_results, f, indent=4)
    print(f"Saved comparison metrics to {metrics_path}")

    # 6. Hyperparameter Tuning for XGBoost
    print("\nRunning Hyperparameter Tuning on XGBoost...")
    # Base XGBoost regressor
    xgb_reg = xgb.XGBRegressor(random_state=42, n_jobs=-1)
    
    # Preprocess training data for manual tuning setup
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_distributions = {
        'n_estimators': [100, 200, 300],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }
    
    # Use RandomizedSearchCV for faster search
    search = RandomizedSearchCV(
        estimator=xgb_reg,
        param_distributions=param_distributions,
        n_iter=10,
        scoring='r2',
        cv=5,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    search.fit(X_train_scaled, y_train)
    print("Best XGBoost Parameters found:", search.best_params_)
    print(f"Best Validation R2: {search.best_score_:.4f}")
    
    tuned_xgb = search.best_estimator_
    
    # Evaluate Tuned Model on Test Set
    y_pred_tuned = tuned_xgb.predict(X_test_scaled)
    tuned_r2 = r2_score(y_test, y_pred_tuned)
    tuned_mae = mean_absolute_error(y_test, y_pred_tuned)
    tuned_rmse = np.sqrt(mean_squared_error(y_test, y_pred_tuned))
    
    print("\nTuned XGBoost Test Performance:")
    print(f"  R2: {tuned_r2:.4f} | MAE: {tuned_mae:.2f} | RMSE: {tuned_rmse:.2f}")

    # Compare with default XGBoost and other models
    best_model_name = comparison_df['R2_Score'].idxmax()
    best_default_r2 = comparison_df.loc[best_model_name, 'R2_Score']
    
    print(f"\nDefault Best Model is {best_model_name} with Test R2: {best_default_r2:.4f}")
    
    # Determine the final model to serialize
    if tuned_r2 > best_default_r2 or best_model_name == "XGBoost":
        print(f"Saving Tuned XGBoost Pipeline as final model (Test R2: {tuned_r2:.4f}).")
        final_model = tuned_xgb
        # Update metrics for Tuned XGBoost in the JSON
        comparison_results["Tuned XGBoost"] = {
            "R2_Score": float(tuned_r2),
            "MAE": float(tuned_mae),
            "RMSE": float(tuned_rmse),
            "CV_R2_Mean": float(search.best_score_)
        }
        with open(metrics_path, "w") as f:
            json.dump(comparison_results, f, indent=4)
    else:
        print(f"Saving default {best_model_name} Pipeline as final model (Test R2: {best_default_r2:.4f}).")
        # Extract regressor from pipeline
        best_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', models[best_model_name])
        ])
        best_pipeline.fit(X_train, y_train)
        final_model = best_pipeline.named_steps['regressor']
        # Re-fit scaler for consistency
        scaler = best_pipeline.named_steps['scaler']

    # 7. Create Final Production Pipeline
    final_pipeline = Pipeline([
        ('scaler', scaler),
        ('regressor', final_model)
    ])
    
    # Fit the pipeline on the full training set
    final_pipeline.fit(X_train, y_train)
    
    # Save Pipeline
    model_save_path = "model.pkl"
    joblib.dump(final_pipeline, model_save_path)
    print(f"Production pipeline successfully saved to {model_save_path}!")

    # 8. Feature Importance Plot
    print("\nGenerating Feature Importance Plot...")
    if hasattr(final_model, 'feature_importances_'):
        importances = final_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importances[indices], y=np.array(features)[indices], palette='viridis')
        plt.title('Trained Model Feature Importances', fontsize=14, fontweight='bold')
        plt.xlabel('Relative Importance')
        plt.ylabel('Features')
        plt.tight_layout()
        
        importance_img_path = "images/feature_importance.png"
        plt.savefig(importance_img_path, dpi=150)
        plt.close()
        print(f"Feature importance plot saved to {importance_img_path}")
    else:
        print("Feature importances not available for the final selected model.")

    print("\n" + "="*60)
    print("Model Training Pipeline Completed Successfully!")
    print("="*60)

if __name__ == "__main__":
    main()
