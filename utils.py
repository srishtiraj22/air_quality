import streamlit as st

def get_aqi_category_and_info(aqi_value):
    """
    Returns the AQI category, color code, health impact message, and action advice 
    based on CPCB (Central Pollution Control Board, India) standards.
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
            "impact": "May cause respiratory illness on prolonged exposure. Effect may be more pronounced in people with lung and heart diseases.",
            "advice": "Restrict outdoor activities. Keep windows closed and run air purifiers if available. Wear an N95 mask if stepping out.",
            "bg_gradient": "linear-gradient(135deg, #f857a6, #ff5858)"
        }
    else:
        return {
            "category": "Severe",
            "color": "#7E0023",
            "text_color": "#FFFFFF",
            "impact": "May cause respiratory effects even on healthy people and serious health impacts on people with lung/heart diseases. Affected even during light physical activity.",
            "advice": "Emergency condition. Stay strictly indoors, keep doors/windows closed. Sensitive individuals should relocate to cleaner areas if possible.",
            "bg_gradient": "linear-gradient(135deg, #870000, #190A05)"
        }

def get_feature_descriptions():
    """
    Returns descriptions, typical ranges, and units for all the features used in the model.
    """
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
    """
    Returns preset configurations of features representing typical environmental states.
    """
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
    """
    Injects custom styles into Streamlit to create a professional dark mode / modern layout.
    """
    st.markdown("""
        <style>
        /* Main page typography and font setting */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        /* App background and custom spacing */
        .main {
            background-color: #0d1117;
            color: #c9d1d9;
        }
        
        /* Sidebar styling styling */
        section[data-testid="stSidebar"] {
            background-color: #161b22;
            border-right: 1px solid #30363d;
        }
        
        /* Typography overrides */
        h1 {
            color: #ffffff;
            font-weight: 700;
            letter-spacing: -0.5px;
        }
        h2, h3 {
            color: #58a6ff;
            font-weight: 600;
        }
        
        /* Beautiful cards using CSS variables */
        .glass-card {
            background: rgba(22, 27, 34, 0.7);
            border-radius: 12px;
            border: 1px solid #30363d;
            padding: 24px;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
            backdrop-filter: blur(5px);
            -webkit-backdrop-filter: blur(5px);
            margin-bottom: 20px;
            transition: all 0.3s ease;
        }
        .glass-card:hover {
            border-color: #58a6ff;
            box-shadow: 0 4px 30px rgba(88, 166, 255, 0.1);
        }
        
        /* Big output numbers */
        .aqi-number {
            font-size: 72px;
            font-weight: 700;
            line-height: 1.0;
            margin: 10px 0;
            font-family: 'Outfit', sans-serif;
        }
        
        /* Custom prediction badge */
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
        
        /* Buttons design */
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
        
        /* Accent elements */
        .text-accent {
            color: #58a6ff;
            font-weight: 600;
        }
        
        /* Info boxes */
        .info-box {
            background-color: #1f242c;
            border-left: 5px solid #21262d;
            border-radius: 0 8px 8px 0;
            padding: 12px;
            margin: 10px 0;
        }
        </style>
    """, unsafe_allow_html=True)
