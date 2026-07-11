# AeroScope: End-to-End Air Quality Index (AQI) Prediction Engine

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Streamlit App](https://static.streamlit.io/badge_gradient.svg)](https://share.streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

AeroScope is a production-ready, end-to-end Machine Learning and Data Science project that predicts the **Air Quality Index (AQI)** using chemical pollutant concentrations and meteorological parameters. Built with Python, Scikit-learn, XGBoost, and deployed as a highly interactive, custom-styled Streamlit web application.

---

## 🏗️ Project Architecture

```text
air_qualty_index/
├── app.py                      # Streamlit web application
├── requirements.txt            # Python library dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore file
│
├── dataset/
│     └── air_quality.csv       # Cleaned & enriched AQI dataset
│
├── models/
│     ├── aqi_model.pkl         # Best-performing trained model (joblib)
│     ├── preprocessor.pkl      # Preprocessing StandardScaler (joblib)
│     ├── model_comparison.csv  # Performance metrics across all models
│     └── evaluation_results.json # Metric evaluations, RMSE, MAE, R² data
│
├── notebooks/
│     └── aqi_analysis.ipynb    # Jupyter notebook containing EDA & modeling steps
│
├── src/
│     ├── __init__.py           # Package initializer
│     ├── preprocessing.py      # Cleaning, splitting, scaling, encoding pipelines
│     ├── train_model.py        # Dataset loading, weather enrichment, benchmark training, and tuning
│     ├── predict.py            # Inference pipeline wrapping prediction
│     └── utils.py              # Directory helper, preset scenarios, CSS, and CPCB mappings
│
└── assets/
      └── images/               # Visual assets / static EDA charts / screenshot placeholders
```

---

## 🌟 Key Features

1. **CPCB Standard Evaluation:** Uses the official Indian Central Pollution Control Board (CPCB) methodology to translate predicted AQI scores into qualitative categories (Good, Satisfactory, Moderate, Poor, Very Poor, Severe) with color-coded alerts and specific health advisories.
2. **Weather Enrichment Engine:** Combines raw CPCB pollutant data with location-specific (coastal vs. inland) and seasonal (Winter, Summer, Monsoon, Post-Monsoon) weather features (`Temperature`, `Humidity`, `Wind Speed`, `Rainfall`) to replicate real-world atmosphere interactions.
3. **ML Comparative Study:** Evaluates 6 regression algorithms:
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
   - Gradient Boosting Regressor
   - XGBoost Regressor
   - Extra Trees Regressor
4. **Hyperparameter Tuning:** Fine-tunes the XGBoost algorithm utilizing Scikit-learn's `RandomizedSearchCV`.
5. **Polished Dashboard Interface:** A responsive custom UI styled with Glassmorphism container borders, modern font weights (Google Fonts Inter/Outfit), quick-load scenario presets, and tab-organized interactive graphs.

---

## 📊 Dataset & Preprocessing

The pollutants are sourced from the **India Air Quality CPCB Dataset (2015-2020)**.

### Weather Data Generation Strategy
Since the raw pollutant data does not contain weather observations, weather variables are synthetically generated based on historical climatology statistics for Indian cities:
* **Coastal Cities:** (e.g. Mumbai, Chennai, Kolkata) features moderate temperatures and higher relative humidity year-round.
* **Inland Cities:** (e.g. Delhi, Ahmedabad, Lucknow) exhibits cold, dry winters and extremely hot, dry summers.
* **Seasonal Profiles:** Simulates winter temperature inversions (low temperature/wind trapping pollutants) and monsoon washouts (rain precipitation cleaning the air).

### Imputation & Scaling
* Missing pollutant columns are imputed using **City + Month** grouped medians, followed by **Month** medians, ensuring localized seasonal adjustments.
* Feature inputs are scaled using `StandardScaler` inside a unified `scikit-learn Pipeline` to eliminate data leakage and ensure standard inputs during inference.

---

## ⚙️ Model Performance & Comparisons

All models were evaluated on an 80/20 test split (24,850 total rows):

| Model Algorithm | Test R² Score | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | 5-Fold CV R² Mean |
| :--- | :---: | :---: | :---: | :---: |
| **Extra Trees** | **0.9037** | **20.78** | **42.00** | **0.9063** |
| **Random Forest** | 0.9026 | 21.08 | 42.23 | 0.9033 |
| **Gradient Boosting** | 0.8887 | 24.14 | 45.15 | 0.8968 |
| **XGBoost (Tuned)** | 0.8989 | 22.12 | 43.02 | 0.9029 |
| **Linear Regression** | 0.8108 | 30.84 | 58.86 | 0.8601 |
| **Decision Tree** | 0.7762 | 30.09 | 64.01 | 0.8108 |

*Note: The **Extra Trees Regressor** achieved the highest overall score and was exported as the production inference model (`model.pkl`).*

---

## 🛠️ Installation & Local Execution

### 1. Clone the Workspace
Ensure you have cloned this repository and navigate to the project folder:
```bash
cd Air-Quality-Index-Prediction
```

### 2. Create and Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Re-train Models (Optional)
The pre-trained model weights are saved in `models/aqi_model.pkl`. To re-train or generate new metrics:
```bash
python3 src/train_model.py
```

### 5. Launch Streamlit Application
```bash
streamlit run app.py
```

---

## ☁️ Deployment (Streamlit Community Cloud)

This project is configured to run out-of-the-box on Streamlit Community Cloud:
1. Push this project folder to your GitHub account.
2. Visit [Streamlit Share](https://share.streamlit.io/) and link your account.
3. Select your repository, branch (`main`), and target file (`app.py`).
4. Click **Deploy**. Streamlit will automatically read `requirements.txt` and instantiate the server.

---

## 🔮 Future Improvements

1. **Real-time API Integration:** Fetch current real-time pollutant readings from the OpenWeather API or the Indian Government Open Data portal (data.gov.in).
2. **Time Series Forecasting:** Add LSTM or Prophet forecasting sheets to predict the AQI for the next 7 days.
3. **Location-based Recommendations:** Use IP geocoding to automatically pull local weather conditions and pre-fill form sliders.

---

## 📄 License
Distributed under the MIT License. See `LICENSE` for more information.
