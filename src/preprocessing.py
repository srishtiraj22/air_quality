import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def clean_and_impute_pollutants(df):
    """
    Imputes missing values for pollutants using City and Month medians.
    """
    pollutant_cols = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
    
    # Impute missing values
    for col in pollutant_cols:
        if col in df.columns and df[col].isnull().sum() > 0:
            # 1. City + Month median
            df[col] = df.groupby(['City', 'Month'])[col].transform(lambda x: x.fillna(x.median()))
            # 2. Month median for remaining
            df[col] = df.groupby(['Month'])[col].transform(lambda x: x.fillna(x.median()))
            # 3. Global median for residual nulls
            df[col] = df[col].fillna(df[col].median())
            
    return df

def prepare_train_test_split(df, features, target, test_size=0.2, random_state=42):
    """
    Splits features and target into training and testing sets.
    """
    X = df[features]
    y = df[target]
    
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def get_fitted_scaler(X_train):
    """
    Fits and returns a StandardScaler on the training data.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler
