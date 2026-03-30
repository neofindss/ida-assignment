import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------------------------------------------------------
# 1. Load the Saved Model and Scaler
# -------------------------------------------------------------------------
@st.cache_resource # This caches the model so it doesn't reload on every button click
def load_assets():
    model = joblib.load('best_mobile_price_model.pkl')
    scaler = joblib.load('feature_scaler.pkl')
    return model, scaler

try:
    model, scaler = load_assets()
    assets_loaded = True
except FileNotFoundError:
    assets_loaded = False
    st.error("Error: 'best_mobile_price_model.pkl' or 'feature_scaler.pkl' not found. Please run your Jupyter Notebook first to generate these files.")

# -------------------------------------------------------------------------
# 2. Build the Streamlit User Interface
# -------------------------------------------------------------------------
st.set_page_config(page_title="Mobile Price Predictor", layout="centered")

st.title("📱 Mobile Price Range Predictor")
st.markdown("""
This application classifies mobile phones into four price ranges based on their technical specifications.
Fill out the specifications below to get a prediction.
""")

st.divider()

if assets_loaded:
    # Use columns to make the UI look cleaner
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Core Hardware")
        battery_power = st.number_input("Battery Power (mAh)", min_value=500, max_value=2000, value=1000)
        ram = st.number_input("RAM (MB)", min_value=256, max_value=4000, value=2048)
        int_memory = st.number_input("Internal Memory (GB)", min_value=2, max_value=64, value=32)
        n_cores = st.slider("Number of CPU Cores", min_value=1, max_value=8, value=4)
        clock_speed = st.slider("Clock Speed (GHz)", min_value=0.5, max_value=3.0, value=1.5, step=0.1)

        st.subheader("Physical Dimensions")
        mobile_wt_label = st.selectbox("Mobile Weight", options=["Low", "Med", "High"], index=1)
        mobile_wt = {"Low": 0, "Med": 1, "High": 2}[mobile_wt_label]
        m_dep = st.slider("Mobile Depth (cm)", min_value=0.1, max_value=1.0, value=0.5, step=0.1)

    with col2:
        st.subheader("Display & Cameras")
        px_height = st.number_input("Pixel Resolution Height", min_value=0, max_value=2000, value=500)
        px_width = st.number_input("Pixel Resolution Width", min_value=500, max_value=2000, value=1000)
        sc_h = st.number_input("Screen Height (cm)", min_value=5, max_value=20, value=12)
        sc_w = st.number_input("Screen Width (cm)", min_value=0, max_value=18, value=5)
        pc = st.number_input("Primary Camera (Megapixels)", min_value=0, max_value=20, value=10)
        fc = st.number_input("Front Camera (Megapixels)", min_value=0, max_value=20, value=5)

    st.divider()
    st.subheader("Connectivity & Features")
    
    # Using checkboxes for binary features (0 or 1)
    col3, col4, col5 = st.columns(3)
    with col3:
        blue = 1 if st.checkbox("Bluetooth") else 0
        dual_sim = 1 if st.checkbox("Dual SIM") else 0
    with col4:
        four_g = 1 if st.checkbox("4G Support", value=True) else 0
        three_g = 1 if st.checkbox("3G Support", value=True) else 0
    with col5:
        touch_screen = 1 if st.checkbox("Touch Screen", value=True) else 0
        wifi = 1 if st.checkbox("WiFi") else 0

    talk_time = st.slider("Talk Time (hours)", min_value=2, max_value=20, value=10)

    # -------------------------------------------------------------------------
    # 3. Prediction Logic
    # -------------------------------------------------------------------------
    st.divider()
    
    # IMPORTANT: This list must exactly match the column order of your X_train dataframe!
    # If standard Kaggle dataset, the alphabetical order is usually:
    # battery_power, blue, clock_speed, dual_sim, fc, four_g, int_memory, m_dep, mobile_wt, 
    # n_cores, pc, px_height, px_width, ram, sc_h, sc_w, talk_time, three_g, touch_screen, wifi
    
    features_list = [
        battery_power, blue, clock_speed, dual_sim, fc, four_g, int_memory, 
        m_dep, mobile_wt, n_cores, pc, px_height, px_width, ram, sc_h, 
        sc_w, talk_time, three_g, touch_screen, wifi
    ]

    feature_names = [
        'battery_power', 'blue', 'clock_speed', 'dual_sim', 'fc', 'four_g',
        'int_memory', 'm_dep', 'mobile_wt', 'n_cores', 'pc', 'px_height',
        'px_width', 'ram', 'sc_h', 'sc_w', 'talk_time', 'three_g',
        'touch_screen', 'wifi'
    ]

    if st.button("Predict Price Range", type="primary"):
        # Create a DataFrame with feature names to match the scaler's expected input
        input_data = pd.DataFrame([features_list], columns=feature_names)
        
        # Scale the data using the saved standard scaler
        scaled_data = pd.DataFrame(scaler.transform(input_data), columns=feature_names)
        
        # Make prediction
        prediction = model.predict(scaled_data)[0]
        
        # Map numerical prediction to readable categories
        price_map = {
            0: ("Low Cost", "🟢"),
            1: ("Medium Cost", "🟡"),
            2: ("High Cost", "🟠"),
            3: ("Premium Cost", "🔴")
        }
        
        label, icon = price_map.get(prediction, ("Unknown", "❓"))
        
        st.success(f"### Predicted Price Range: {icon} {label} (Class {prediction})")