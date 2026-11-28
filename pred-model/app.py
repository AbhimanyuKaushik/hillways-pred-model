import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import date, time

# ---------------------------------------------------------
# Parking Availability Prediction Website
# ---------------------------------------------------------
# Expected model file:
# saved_models/parking_best_model.joblib
#
# IMPORTANT:
# This app expects a model trained to predict occupancy_rate
# using the 20 features listed in FEATURE_COLUMNS below.
# The saved model should be the complete fitted preprocessing
# + model pipeline (for example, a scikit-learn Pipeline).
# ---------------------------------------------------------

st.set_page_config(
    page_title="Smart Parking Predictor",
    page_icon="🅿️",
    layout="centered"
)

MODEL_PATH = Path("parking_best_model.joblib")

FEATURE_COLUMNS = [
    "parking_id",
    "total_spaces",
    "vehicle_type",
    "day_of_week",
    "month",
    "season",
    "is_weekend",
    "is_holiday",
    "weather",
    "temperature_c",
    "local_event",
    "traffic_level",
    "parking_fee_per_hour",
    "security_rating",
    "cctv_available",
    "lighting_available",
    "hour",
    "day",
    "weekday_number",
    "year",
]


@st.cache_resource
def load_model(model_path):
    """Load the trained model once and cache it for the session."""
    return joblib.load(model_path)


def get_season(month):
    """Return the season labels used by the training data."""
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    if month in (10, 11):
        return "Autumn"
    return "Winter"


st.title("🅿️ Smart Parking Availability Predictor")
st.write(
    "Enter a few parking details to estimate occupancy and the "
    "number of available parking spaces."
)

if not MODEL_PATH.exists():
    st.error(f"Model file not found: `{MODEL_PATH}`")
    st.info(
        "Place `parking_best_model.joblib` inside a folder named "
        "`saved_models` next to this Streamlit file."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as error:
    st.error("The model could not be loaded.")
    st.exception(error)
    st.stop()

st.subheader("Enter parking details")

with st.form("parking_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        parking_id = st.text_input("Parking ID", value="P001")
        total_spaces = st.number_input(
            "Total parking spaces",
            min_value=1,
            max_value=10000,
            value=300,
            step=1
        )
        selected_date = st.date_input("Date", value=date(2026, 11, 26))
        selected_time = st.time_input("Arrival time", value=time(10, 0))
        vehicle_type = st.selectbox(
            "Vehicle type",
            ["Car", "Bike", "Bus", "Truck", "Other"],
            index=0
        )
        weather = st.selectbox(
            "Weather",
            ["Sunny", "Cloudy", "Rainy", "Foggy", "Other"],
            index=0
        )

    with col2:
        traffic_level = st.selectbox(
            "Traffic level",
            ["Low", "Moderate", "High"],
            index=1
        )
        temperature_c = st.number_input(
            "Temperature (°C)",
            min_value=-20.0,
            max_value=60.0,
            value=25.0,
            step=0.5
        )
        is_holiday = st.checkbox("Is this date a holiday?", value=False)
        local_event = st.text_input(
            "Local event",
            value="No event recorded"
        )
        parking_fee_per_hour = st.number_input(
            "Parking fee per hour",
            min_value=0.0,
            value=60.0,
            step=5.0
        )
        security_rating = st.slider(
            "Security rating",
            min_value=1,
            max_value=5,
            value=5
        )

    st.markdown("**Parking facilities**")
    facility_col1, facility_col2 = st.columns(2)
    with facility_col1:
        cctv_available = st.checkbox("CCTV available", value=True)
    with facility_col2:
        lighting_available = st.checkbox("Lighting available", value=True)

    submitted = st.form_submit_button(
        "Predict available spaces",
        use_container_width=True
    )

if submitted:
    month = selected_date.month
    day = selected_date.day
    year = selected_date.year
    weekday_number = selected_date.weekday()  # Monday=0, Sunday=6
    day_of_week = selected_date.strftime("%A")
    hour = selected_time.hour
    is_weekend = int(weekday_number >= 5)

    # Keep these labels consistent with the categories in your training data.
    input_row = {
        "parking_id": parking_id,
        "total_spaces": int(total_spaces),
        "vehicle_type": vehicle_type,
        "day_of_week": day_of_week,
        "month": month,
        "season": get_season(month),
        "is_weekend": is_weekend,
        "is_holiday": int(is_holiday),
        "weather": weather,
        "temperature_c": float(temperature_c),
        "local_event": local_event,
        "traffic_level": traffic_level,
        "parking_fee_per_hour": float(parking_fee_per_hour),
        "security_rating": int(security_rating),
        "cctv_available": int(cctv_available),
        "lighting_available": int(lighting_available),
        "hour": hour,
        "day": day,
        "weekday_number": weekday_number,
        "year": year,
    }

    # Match the exact feature order used during model training.
    input_df = pd.DataFrame([input_row], columns=FEATURE_COLUMNS)

    try:
        prediction = float(model.predict(input_df)[0])
        predicted_occupancy = float(np.clip(prediction, 0, 1))

        estimated_occupied = int(round(total_spaces * predicted_occupancy))
        estimated_available = max(0, int(total_spaces) - estimated_occupied)

        st.divider()
        st.subheader("Prediction result")

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Available spaces", f"{estimated_available}")
        metric2.metric("Occupied spaces", f"{estimated_occupied}")
        metric3.metric("Predicted occupancy", f"{predicted_occupancy * 100:.1f}%")

        st.progress(predicted_occupancy)
        st.caption(
            f"Parking ID: {parking_id} · "
            f"Date: {selected_date.strftime('%d %b %Y')} · "
            f"Time: {selected_time.strftime('%H:%M')}"
        )

        if estimated_available == 0:
            st.error("This parking area is predicted to be full.")
        elif estimated_available <= max(2, int(total_spaces * 0.10)):
            st.warning("Few parking spaces are predicted to be available.")
        else:
            st.success("Parking spaces are predicted to be available.")

        st.caption(
            "This is an ML estimate, not a live sensor count. "
            "Actual availability may differ."
        )

    except Exception as error:
        st.error(
            "Prediction failed. Check that the saved model was trained "
            "with the same feature columns and compatible category values."
        )
        st.exception(error)
