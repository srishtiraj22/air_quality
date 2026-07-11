import os
import urllib.request
import numpy as np
import pandas as pd
import streamlit as st

def ensure_directories():
    """
    Ensures that all modular directories (models, dataset, assets/images, notebooks) exist.
    """
    dirs = [
        "dataset",
        "models",
        "notebooks",
        "assets/images"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def download_dataset(url, dest_path):
    """
    Downloads the raw CPCB India Air Quality dataset from a given URL.
    """
    if not os.path.exists(dest_path):
        print(f"Downloading raw dataset from {url}...")
        urllib.request.urlretrieve(url, dest_path)
        print("Download complete.")
    else:
        print("Raw dataset already cached.")

def get_season(month):
    """
    Determines season based on the month (CPCB/Indian standards).
    """
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Summer'
    elif month in [6, 7, 8, 9]:
        return 'Monsoon'
    else:
        return 'Post-Monsoon'

def enrich_weather_data(df):
    """
    Enriches the air quality pollutant dataset with simulated climatological weather variables 
    based on seasons and coastal/inland geography.
    """
    # Group cities into Coastal and Inland
    coastal_cities = ['Chennai', 'Mumbai', 'Kolkata', 'Visakhapatnam', 'Kochi', 'Thiruvananthapuram']
    df['Is_Coastal'] = df['City'].isin(coastal_cities).astype(int)
    df['Date'] = pd.to_datetime(df['Date'])
    df['Month'] = df['Date'].dt.month
    df['Season'] = df['Month'].apply(get_season)

    np.random.seed(42)
    temp, humidity, wind_speed, rainfall = [], [], [], []

    for _, row in df.iterrows():
        season = row['Season']
        is_coastal = row['Is_Coastal']
        
        if is_coastal:
            if season == 'Winter':
                t = np.random.normal(24.0, 1.5)
                h = np.random.normal(68.0, 4.0)
                w = np.random.normal(10.0, 2.0)
                r = np.random.exponential(scale=0.2)
            elif season == 'Summer':
                t = np.random.normal(32.0, 1.5)
                h = np.random.normal(73.0, 3.0)
                w = np.random.normal(14.0, 2.5)
                r = np.random.exponential(scale=0.5)
            elif season == 'Monsoon':
                t = np.random.normal(28.5, 1.2)
                h = np.random.normal(83.0, 4.0)
                w = np.random.normal(17.0, 3.0)
                r = np.random.normal(15.0, 8.0) if np.random.rand() < 0.7 else 0.0
            else:
                t = np.random.normal(27.0, 1.5)
                h = np.random.normal(72.0, 4.0)
                w = np.random.normal(9.0, 2.0)
                r = np.random.exponential(scale=1.0)
        else:  # Inland
            if season == 'Winter':
                t = np.random.normal(15.0, 2.5)
                h = np.random.normal(52.0, 7.0)
                w = np.random.normal(6.5, 1.5)
                r = np.random.exponential(scale=0.1)
            elif season == 'Summer':
                t = np.random.normal(36.5, 3.5)
                h = np.random.normal(28.0, 6.0)
                w = np.random.normal(12.5, 2.5)
                r = np.random.exponential(scale=0.4)
            elif season == 'Monsoon':
                t = np.random.normal(29.8, 1.8)
                h = np.random.normal(76.0, 5.0)
                w = np.random.normal(13.5, 2.5)
                r = np.random.normal(12.0, 6.5) if np.random.rand() < 0.6 else 0.0
            else:
                t = np.random.normal(22.5, 2.5)
                h = np.random.normal(58.0, 6.0)
                w = np.random.normal(7.2, 1.8)
                r = np.random.exponential(scale=0.8)
                
        t = np.clip(t, 2.0, 48.0)
        h = np.clip(h, 5.0, 100.0)
        w = np.clip(w, 0.5, 45.0)
        r = max(0.0, r)
        
        temp.append(t)
        humidity.append(h)
        wind_speed.append(w)
        rainfall.append(r)

    df['Temperature'] = temp
    df['Humidity'] = humidity
    df['Wind Speed'] = wind_speed
    df['Rainfall'] = rainfall
    return df

def get_aqi_category_and_info(aqi_value):
    """
    Returns CPCB category and information mapping.
    """
    aqi_value = round(aqi_value)
    if aqi_value <= 50:
        return {
            "category": "Good",
            "color": "#00E400",
            "text_color": "#000000",
            "impact": "Minimal impact on health.",
            "advice": "Excellent air quality! Perfect day for outdoor activities, sports, and ventilation.",
            "bg_gradient": "linear-gradient(135deg, #11998e, #38ef7d)"
        }
    elif aqi_value <= 100:
        return {
            "category": "Satisfactory",
            "color": "#96E300",
            "text_color": "#000000",
            "impact": "May cause minor breathing discomfort to sensitive people.",
            "advice": "Air quality is acceptable. Sensitive individuals should consider reducing heavy outdoor exertion.",
            "bg_gradient": "linear-gradient(135deg, #a8ff78, #78ffd6)"
        }
    elif aqi_value <= 200:
        return {
            "category": "Moderate",
            "color": "#FFCC00",
            "text_color": "#000000",
            "impact": "May cause breathing discomfort to people with lungs, asthma, and heart diseases.",
            "advice": "Consider reducing intense outdoor activities if you experience symptoms like coughing or throat irritation.",
            "bg_gradient": "linear-gradient(135deg, #FDC830, #F37335)"
        }
    elif aqi_value <= 300:
        return {
            "category": "Poor",
            "color": "#FF7E00",
            "text_color": "#FFFFFF",
            "impact": "May cause breathing discomfort to most people on prolonged exposure.",
            "advice": "Avoid heavy outdoor activities. Sensitive groups should stay indoors as much as possible.",
            "bg_gradient": "linear-gradient(135deg, #e65c00, #F9D423)"
        }
    elif aqi_value <= 400:
        return {
            "category": "Very Poor",
            "color": "#FF0000",
            "text_color": "#FFFFFF",
            "impact": "May cause respiratory illness on prolonged exposure.",
            "advice": "Restrict outdoor activities. Keep windows closed, run purifiers, and wear N95 mask if stepping out.",
            "bg_gradient": "linear-gradient(135deg, #f857a6, #ff5858)"
        }
    else:
        return {
            "category": "Severe",
            "color": "#7E0023",
            "text_color": "#FFFFFF",
            "impact": "May cause respiratory effects even on healthy people and serious health impacts.",
            "advice": "Emergency condition. Stay strictly indoors and keep windows/doors closed.",
            "bg_gradient": "linear-gradient(135deg, #870000, #190A05)"
        }

def get_feature_descriptions():
    return {
        "PM2.5": {"desc": "Particulate Matter < 2.5 µm (Fine inhalable particles)", "unit": "µg/m³", "range": "0 - 500"},
        "PM10": {"desc": "Particulate Matter < 10 µm (Coarse dust particles)", "unit": "µg/m³", "range": "0 - 600"},
        "NO": {"desc": "Nitric Oxide", "unit": "µg/m³", "range": "0 - 150"},
        "NO2": {"desc": "Nitrogen Dioxide", "unit": "µg/m³", "range": "0 - 150"},
        "NOx": {"desc": "Nitrogen Oxides (NO + NO2)", "unit": "µg/m³", "range": "0 - 200"},
        "NH3": {"desc": "Ammonia", "unit": "µg/m³", "range": "0 - 100"},
        "CO": {"desc": "Carbon Monoxide", "unit": "mg/m³", "range": "0 - 10"},
        "SO2": {"desc": "Sulfur Dioxide", "unit": "µg/m³", "range": "0 - 150"},
        "O3": {"desc": "Ozone", "unit": "µg/m³", "range": "0 - 200"},
        "Benzene": {"desc": "Benzene (Volatile Organic Compound)", "unit": "µg/m³", "range": "0 - 30"},
        "Toluene": {"desc": "Toluene (Volatile Organic Compound)", "unit": "µg/m³", "range": "0 - 50"},
        "Xylene": {"desc": "Xylene (Volatile Organic Compound)", "unit": "µg/m³", "range": "0 - 30"},
        "Temperature": {"desc": "Ambient Air Temperature", "unit": "°C", "range": "0 - 50"},
        "Humidity": {"desc": "Relative Humidity", "unit": "%", "range": "5 - 100"},
        "Wind Speed": {"desc": "Average Wind Speed", "unit": "km/h", "range": "0 - 45"},
        "Rainfall": {"desc": "Precipitation/Rainfall volume", "unit": "mm", "range": "0 - 100"}
    }

def get_sample_inputs():
    return {
        "Clean Forest/Mountain Air (Good)": {
            "PM2.5": 12.0, "PM10": 25.0, "NO": 2.5, "NO2": 5.0, "NOx": 6.5, "NH3": 1.2,
            "CO": 0.35, "SO2": 4.5, "O3": 25.0, "Benzene": 0.05, "Toluene": 0.1, "Xylene": 0.02,
            "Temperature": 22.0, "Humidity": 45.0, "Wind Speed": 14.0, "Rainfall": 0.0
        },
        "Typical Clean Coastal Day (Satisfactory)": {
            "PM2.5": 28.0, "PM10": 55.0, "NO": 5.0, "NO2": 12.0, "NOx": 14.5, "NH3": 3.8,
            "CO": 0.52, "SO2": 8.0, "O3": 35.0, "Benzene": 0.35, "Toluene": 0.8, "Xylene": 0.22,
            "Temperature": 29.0, "Humidity": 78.0, "Wind Speed": 16.0, "Rainfall": 0.0
        },
        "Average Summer Day in City (Moderate)": {
            "PM2.5": 65.0, "PM10": 115.0, "NO": 12.0, "NO2": 28.0, "NOx": 32.0, "NH3": 12.0,
            "CO": 1.10, "SO2": 15.0, "O3": 55.0, "Benzene": 1.5, "Toluene": 3.5, "Xylene": 0.8,
            "Temperature": 35.0, "Humidity": 32.0, "Wind Speed": 11.5, "Rainfall": 0.0
        },
        "Polluted Industrial Zone (Poor)": {
            "PM2.5": 115.0, "PM10": 220.0, "NO": 35.0, "NO2": 52.0, "NOx": 68.0, "NH3": 24.0,
            "CO": 2.10, "SO2": 32.0, "O3": 85.0, "Benzene": 4.5, "Toluene": 12.0, "Xylene": 3.8,
            "Temperature": 28.0, "Humidity": 55.0, "Wind Speed": 6.5, "Rainfall": 0.0
        },
        "Stubble Burning Winter Day (Severe)": {
            "PM2.5": 380.0, "PM10": 510.0, "NO": 72.0, "NO2": 95.0, "NOx": 125.0, "NH3": 48.0,
            "CO": 4.80, "SO2": 55.0, "O3": 120.0, "Benzene": 9.5, "Toluene": 22.0, "Xylene": 8.2,
            "Temperature": 12.0, "Humidity": 75.0, "Wind Speed": 3.5, "Rainfall": 0.0
        }
    }

def inject_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        .main {
            background-color: #0d1117;
            color: #c9d1d9;
        }
        
        section[data-testid="stSidebar"] {
            background-color: #161b22;
            border-right: 1px solid #30363d;
        }
        
        h1 {
            color: #ffffff;
            font-weight: 700;
            letter-spacing: -0.5px;
        }
        h2, h3 {
            color: #58a6ff;
            font-weight: 600;
        }
        
        .glass-card {
            background: rgba(22, 27, 34, 0.7);
            border-radius: 12px;
            border: 1px solid #30363d;
            padding: 24px;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
            backdrop-filter: blur(5px);
            margin-bottom: 20px;
        }
        
        .aqi-number {
            font-size: 72px;
            font-weight: 700;
            line-height: 1.0;
            margin: 10px 0;
            font-family: 'Outfit', sans-serif;
        }
        
        .aqi-badge {
            display: inline-block;
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 16px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 12px;
        }
        
        div.stButton > button:first-child {
            background: linear-gradient(135deg, #1f6feb, #58a6ff);
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: 8px;
            font-weight: 600;
            font-size: 16px;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            width: 100%;
        }
        div.stButton > button:first-child:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(88, 166, 255, 0.4);
            background: linear-gradient(135deg, #58a6ff, #1f6feb);
        }
        </style>
    """, unsafe_allow_html=True)
