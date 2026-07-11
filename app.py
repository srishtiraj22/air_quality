import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import joblib
from PIL import Image

# Import utility functions
import utils

# Set page config
st.set_page_config(
    page_title="AeroScope - Production AQI Predictor",
    page_icon="💨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS styles
utils.inject_custom_css()

# Cache model loading for performance
@st.cache_resource
def load_model():
    model_path = "model.pkl"
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            st.error(f"Error loading model from {model_path}: {e}")
            return None
    return None

# Load cached data and config
model_pipeline = load_model()

# Title and Logo
st.sidebar.markdown("<h2 style='text-align: center; color: white; margin-bottom: 0;'>AeroScope 💨</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; color: #8b949e; font-size: 14px;'>Production AQI Engine</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# Navigation menu
menu = st.sidebar.radio(
    "Navigate Project",
    ["🏠 AQI Predictor", "📊 Analytics & EDA", "⚙️ Model Evaluation"],
    index=0
)



# ==========================================
# PAGE 1: AQI Predictor
# ==========================================
if menu == "🏠 AQI Predictor":
    st.markdown("<h1>Air Quality Index (AQI) Predictor</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 16px; color: #8b949e;'>Adjust the pollutant concentrations and meteorological parameters to predict the Air Quality Index (AQI) in real-time.</p>", unsafe_allow_html=True)
    
    if model_pipeline is None:
        st.warning("⚠️ The model weights file (`model.pkl`) is missing. Please run `train_model.py` to train and save the model before attempting predictions.")
    else:
        # Load preset sample scenarios
        presets = utils.get_sample_inputs()
        
        col_preset, col_reset = st.columns([3, 1])
        with col_preset:
            selected_preset = st.selectbox(
                "💡 Quick Load Preset Scenario",
                ["Manual Input (Adjust Sliders)"] + list(presets.keys()),
                help="Select a preset scenario to pre-populate all input values below."
            )
        with col_reset:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Reset Inputs"):
                selected_preset = "Manual Input (Adjust Sliders)"
                st.rerun()
        
        # Load data from preset if selected
        current_values = {}
        feature_desc = utils.get_feature_descriptions()
        
        if selected_preset != "Manual Input (Adjust Sliders)":
            current_values = presets[selected_preset]
        
        # Input Form Layout
        st.markdown("<h3>Configure Environmental Inputs</h3>", unsafe_allow_html=True)
        
        with st.form("aqi_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("<div style='background-color: #161b22; padding: 12px; border-radius: 8px; border: 1px solid #30363d;'>", unsafe_allow_html=True)
                st.markdown("<p style='font-weight: bold; color: #58a6ff; font-size: 16px; margin-bottom: 5px;'>💨 Pollutant Parameters (µg/m³)</p>", unsafe_allow_html=True)
                
                # PM2.5
                val = current_values.get("PM2.5", 35.0)
                pm25 = st.slider("PM2.5 (Fine Particles)", 0.0, 500.0, float(val), 0.5, help=feature_desc["PM2.5"]["desc"])
                
                # PM10
                val = current_values.get("PM10", 70.0)
                pm10 = st.slider("PM10 (Coarse Particles)", 0.0, 600.0, float(val), 1.0, help=feature_desc["PM10"]["desc"])
                
                # NO, NO2, NOx
                col_no, col_no2, col_nox = st.columns(3)
                with col_no:
                    val = current_values.get("NO", 8.0)
                    no = st.number_input("NO (Nitric Oxide)", 0.0, 200.0, float(val), step=0.1, help=feature_desc["NO"]["desc"])
                with col_no2:
                    val = current_values.get("NO2", 18.0)
                    no2 = st.number_input("NO2 (Nitrogen Dioxide)", 0.0, 200.0, float(val), step=0.1, help=feature_desc["NO2"]["desc"])
                with col_nox:
                    val = current_values.get("NOx", 22.0)
                    nox = st.number_input("NOx (Total NOx)", 0.0, 250.0, float(val), step=0.1, help=feature_desc["NOx"]["desc"])
                
                # NH3
                val = current_values.get("NH3", 15.0)
                nh3 = st.slider("NH3 (Ammonia)", 0.0, 150.0, float(val), 0.5, help=feature_desc["NH3"]["desc"])
                
                # CO
                val = current_values.get("CO", 0.8)
                co = st.slider("CO (Carbon Monoxide) (mg/m³)", 0.0, 15.0, float(val), 0.05, help=feature_desc["CO"]["desc"])
                
                # SO2
                val = current_values.get("SO2", 12.0)
                so2 = st.slider("SO2 (Sulfur Dioxide)", 0.0, 150.0, float(val), 0.5, help=feature_desc["SO2"]["desc"])
                
                # O3
                val = current_values.get("O3", 40.0)
                o3 = st.slider("O3 (Ozone)", 0.0, 250.0, float(val), 0.5, help=feature_desc["O3"]["desc"])
                st.markdown("</div>", unsafe_allow_html=True)
                
            with col2:
                st.markdown("<div style='background-color: #161b22; padding: 12px; border-radius: 8px; border: 1px solid #30363d; height: 100%;'>", unsafe_allow_html=True)
                st.markdown("<p style='font-weight: bold; color: #58a6ff; font-size: 16px; margin-bottom: 5px;'>☀️ Meteorological & VOC Parameters</p>", unsafe_allow_html=True)
                
                # Weather variables
                val = current_values.get("Temperature", 25.0)
                temp = st.slider("Temperature (°C)", 0.0, 50.0, float(val), 0.5, help=feature_desc["Temperature"]["desc"])
                
                val = current_values.get("Humidity", 50.0)
                humidity = st.slider("Relative Humidity (%)", 5.0, 100.0, float(val), 1.0, help=feature_desc["Humidity"]["desc"])
                
                val = current_values.get("Wind Speed", 12.0)
                wind = st.slider("Wind Speed (km/h)", 0.0, 45.0, float(val), 0.5, help=feature_desc["Wind Speed"]["desc"])
                
                val = current_values.get("Rainfall", 0.0)
                rain = st.slider("Rainfall (mm)", 0.0, 100.0, float(val), 0.1, help=feature_desc["Rainfall"]["desc"])
                
                st.markdown("---")
                st.markdown("<p style='font-weight: bold; color: #58a6ff; font-size: 14px; margin-bottom: 3px;'>🧪 Volatile Organic Compounds (VOCs) (µg/m³)</p>", unsafe_allow_html=True)
                
                # VOCs
                col_b, col_t, col_x = st.columns(3)
                with col_b:
                    val = current_values.get("Benzene", 1.2)
                    benzene = st.number_input("Benzene", 0.0, 50.0, float(val), step=0.1, help=feature_desc["Benzene"]["desc"])
                with col_t:
                    val = current_values.get("Toluene", 3.0)
                    toluene = st.number_input("Toluene", 0.0, 80.0, float(val), step=0.1, help=feature_desc["Toluene"]["desc"])
                with col_x:
                    val = current_values.get("Xylene", 0.5)
                    xylene = st.number_input("Xylene", 0.0, 50.0, float(val), step=0.1, help=feature_desc["Xylene"]["desc"])
                st.markdown("</div>", unsafe_allow_html=True)
                
            st.markdown("<br>", unsafe_allow_html=True)
            submit_btn = st.form_submit_button("📊 Predict Air Quality Index")
            
        if submit_btn:
            # Validate values (anti-negative values is handled by streamlit limits but check just in case)
            input_data = pd.DataFrame([{
                "PM2.5": pm25, "PM10": pm10, "NO": no, "NO2": no2, "NOx": nox, "NH3": nh3,
                "CO": co, "SO2": so2, "O3": o3, "Benzene": benzene, "Toluene": toluene,
                "Xylene": xylene, "Temperature": temp, "Humidity": humidity, "Wind Speed": wind,
                "Rainfall": rain
            }])
            
            # Predict
            try:
                pred = model_pipeline.predict(input_data)[0]
                # Ensure AQI prediction is not negative
                pred = max(0.0, pred)
                
                # Fetch details
                aqi_details = utils.get_aqi_category_and_info(pred)
                
                # Display Prediction result with high aesthetics
                st.markdown("---")
                st.markdown("<h2>Prediction Results</h2>", unsafe_allow_html=True)
                
                # Glassmorphic Box
                html_str = f"""
                <div style="background: {aqi_details['bg_gradient']}; border-radius: 12px; padding: 30px; color: {aqi_details['text_color']}; box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2); border: 1px solid rgba(255, 255, 255, 0.1);">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                        <div>
                            <span class="aqi-badge" style="background-color: rgba(0,0,0,0.15); border: 1px solid rgba(255,255,255,0.2); color: {aqi_details['text_color']};">{aqi_details['category']}</span>
                            <div class="aqi-number">{round(pred)}</div>
                            <h3 style="color: {aqi_details['text_color']}; margin-top:0;">Predicted Air Quality Index</h3>
                        </div>
                        <div style="max-width: 450px; background-color: rgba(255, 255, 255, 0.12); padding: 18px; border-radius: 8px;">
                            <p style="margin-top:0; font-weight: bold; font-size:16px;">💡 Health Impact Summary</p>
                            <p style="font-size:14px; line-height: 1.4; margin-bottom: 12px;">{aqi_details['impact']}</p>
                            <p style="margin-top:0; font-weight: bold; font-size:16px;">🛡️ Precautionary Advice</p>
                            <p style="font-size:14px; line-height: 1.4; margin-bottom: 0;">{aqi_details['advice']}</p>
                        </div>
                    </div>
                </div>
                """
                st.markdown(html_str, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Prediction failed: {e}")

# ==========================================
# PAGE 2: Analytics & EDA
# ==========================================
elif menu == "📊 Analytics & EDA":
    st.markdown("<h1>Exploratory Data Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 16px; color: #8b949e;'>Detailed insights into the distribution of pollutants, correlation with weather, and seasonal variations.</p>", unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["💡 AQI Distributions", "📈 Correlation & Trends", "⚠️ Outliers & Scatter"])
    
    with tab1:
        st.markdown("<h3>Air Quality Distribution</h3>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            if os.path.exists("images/aqi_distribution.png"):
                st.image("images/aqi_distribution.png", caption="Distribution of AQI values across the dataset", use_container_width=True)
            else:
                st.info("AQI Distribution image not found. Run dataset prep/EDA scripts.")
        with col2:
            if os.path.exists("images/aqi_category_distribution.png"):
                st.image("images/aqi_category_distribution.png", caption="CPCB Categorical AQI Distribution count", use_container_width=True)
            else:
                st.info("AQI Category Distribution image not found. Run dataset prep/EDA scripts.")
                
        st.markdown("""
        **Observations on Distribution:**
        - The distribution of AQI values is heavily skewed to the right (positive skew), signifying that while moderate and satisfactory air quality is common, extremely poor and severe pollution events frequently occur (values exceeding 300 or 400).
        - A significant fraction of days falls into 'Moderate' and 'Satisfactory' categories, but the occurrences of 'Very Poor' and 'Severe' categories demonstrate the regular severity of the regional pollution.
        """)
        
    with tab2:
        st.markdown("<h3>Correlation Heatmap & Seasonal Line Graph</h3>", unsafe_allow_html=True)
        col1, col2 = st.columns([1.2, 1])
        with col1:
            if os.path.exists("images/correlation_heatmap.png"):
                st.image("images/correlation_heatmap.png", caption="Heatmap showing Pearson correlations", use_container_width=True)
            else:
                st.info("Correlation Heatmap image not found.")
        with col2:
            if os.path.exists("images/monthly_aqi_trend.png"):
                st.image("images/monthly_aqi_trend.png", caption="Average monthly AQI variation", use_container_width=True)
            else:
                st.info("Monthly AQI Trend image not found.")
                
        st.markdown("""
        **Observations on Trends & Correlations:**
        - **Particulate Matter (PM2.5, PM10)** shows an extremely high positive correlation with overall AQI (~0.85-0.90), signifying they are the primary pollutants driving the calculated AQI.
        - **Temperature and Wind Speed** show moderate negative correlation with AQI. Higher wind speeds disperse particles quickly (improving AQI), whereas lower wind speeds and cold temperatures in winter trap particles near the ground.
        - **Seasonal Trends:** AQI values peak during late autumn and winter (November - January) due to crop burning and weather inversion. Conversely, the monsoon season (July - September) sees a sharp improvement in AQI due to rain washing out particulates.
        """)
        
    with tab3:
        st.markdown("<h3>Outliers and Feature Interactions</h3>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            if os.path.exists("images/pollutant_outliers.png"):
                st.image("images/pollutant_outliers.png", caption="Boxplot of pollutant concentrations showing outliers (Log Scale)", use_container_width=True)
            else:
                st.info("Outliers image not found.")
        with col2:
            if os.path.exists("images/pollutants_vs_aqi.png"):
                st.image("images/pollutants_vs_aqi.png", caption="Scatter plot of PM2.5 and PM10 vs AQI", use_container_width=True)
            else:
                st.info("Scatter plot image not found.")
                
        st.markdown("""
        **Outlier & Feature Interaction Analysis:**
        - The boxplot highlights a substantial number of outlier points in concentrations of key pollutants, especially during winter pollution waves.
        - The scatter plots illustrate a strong, roughly linear relationship between particulate matter concentrations (PM2.5, PM10) and AQI, highlighting their importance as indicators.
        """)

# ==========================================
# PAGE 3: Model Performance
# ==========================================
elif menu == "⚙️ Model Evaluation":
    st.markdown("<h1>Machine Learning Model Comparison & Evaluation</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 16px; color: #8b949e;'>A comparative review of six different machine learning regression algorithms trained on the dataset.</p>", unsafe_allow_html=True)
    
    # Load comparison JSON
    metrics_path = "images/model_comparison.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics_dict = json.load(f)
            
        metrics_df = pd.DataFrame(metrics_dict).T
        # Rename column headers for clean display
        metrics_df.columns = ["R² Score", "Mean Absolute Error (MAE)", "Root Mean Squared Error (RMSE)", "5-Fold CV R² Mean"]
        
        st.markdown("<h3>Algorithm Performance Metrics</h3>", unsafe_allow_html=True)
        st.dataframe(metrics_df.style.highlight_max(subset=["R² Score", "5-Fold CV R² Mean"], color="#1f422e").highlight_min(subset=["Mean Absolute Error (MAE)", "Root Mean Squared Error (RMSE)"], color="#1f422e"), use_container_width=True)
        
        # Highlight best model
        best_model = metrics_df["R² Score"].idxmax()
        st.info(f"🏆 **Best Performing Model:** **{best_model}** with an R² Score of **{metrics_df.loc[best_model, 'R² Score']:.4f}** and an MAE of **{metrics_df.loc[best_model, 'Mean Absolute Error (MAE)']:.2f}**.")
    else:
        st.warning("Model comparison metrics JSON not found. Run model training pipeline.")
        
    st.markdown("---")
    st.markdown("<h3>Feature Importance</h3>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([1.5, 1])
    with col1:
        if os.path.exists("images/feature_importance.png"):
            st.image("images/feature_importance.png", caption="Model relative feature importances", use_container_width=True)
        else:
            st.info("Feature importance plot not found.")
    with col2:
        st.markdown("""
        **Feature Importance Insights:**
        - **PM2.5 and PM10** dominate the feature importance weights. This aligns with EDA finding that particulate concentrations are the primary drivers of AQI in India.
        - Among meteorological features, **Wind Speed** and **Temperature** represent the most significant weather factors, as they govern the atmospheric dispersal of particulates.
        - Chemical pollutants like **SO2, CO, and NO2** show moderate relative importance, whereas VOCs (Benzene, Xylene) have smaller importances because they are typically present in minute traces.
        """)
