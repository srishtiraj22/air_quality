import os
import joblib
import pandas as pd
import numpy as np

class AQIInferencePipeline:
    """
    Production inference pipeline that wraps preprocessor loading, model loading, 
    input validation, scaling, and predicted value calculation.
    """
    def __init__(self, model_path="models/aqi_model.pkl", preprocessor_path="models/preprocessor.pkl"):
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.model = None
        self.preprocessor = None
        self._load_pipeline_components()

    def _load_pipeline_components(self):
        """Loads model and preprocessing scaler from disk."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}. Train the model first.")
        if not os.path.exists(self.preprocessor_path):
            raise FileNotFoundError(f"Preprocessor file not found at {self.preprocessor_path}. Train the model first.")

        self.model = joblib.load(self.model_path)
        self.preprocessor = joblib.load(self.preprocessor_path)

    def predict(self, input_features):
        """
        Takes input features as a dictionary or pandas DataFrame, 
        applies preprocessing scale transformations, and returns the predicted AQI value.
        """
        # Ensure DataFrame shape
        if isinstance(input_features, dict):
            df_input = pd.DataFrame([input_features])
        elif isinstance(input_features, pd.DataFrame):
            df_input = input_features.copy()
        else:
            raise TypeError("input_features must be a dictionary or a pandas DataFrame.")

        # Expected features order
        expected_features = [
            'PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 
            'Benzene', 'Toluene', 'Xylene', 'Temperature', 'Humidity', 'Wind Speed', 'Rainfall'
        ]
        
        # Select and align columns
        df_aligned = df_input[expected_features]
        
        # Apply standard scaling
        X_scaled = self.preprocessor.transform(df_aligned)
        
        # Generate prediction
        prediction = self.model.predict(X_scaled)[0]
        
        # AQI cannot be physically negative
        return max(0.0, float(prediction))
