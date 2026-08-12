import streamlit as st
import pandas as pd
import pickle

# ==========================
# Page Configuration
# ==========================

st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered"
)

# ==========================
# Title
# ==========================

st.title("🚗 Car Price Prediction")
st.write("Enter the details of the car to estimate its price.")

# ==========================
# Load Trained Model
# ==========================

@st.cache_resource
def load_model():
    with open("LinearRegressionModel.pkl", "rb") as file:
        return pickle.load(file)

try:
    pipe = load_model()
except Exception as e:
    st.error("❌ Error loading the model.")
    st.error(f"Details: {e}")
    st.stop()

# ==========================
# Input Section
# ==========================

st.subheader("Enter Car Details")

name = st.text_input(
    "Car Name",
    value="Maruti Suzuki Swift"
)

company = st.text_input(
    "Company",
    value="Maruti"
)

year = st.number_input(
    "Manufacturing Year",
    min_value=1990,
    max_value=2026,
    value=2019,
    step=1
)

kms_driven = st.number_input(
    "Kilometers Driven",
    min_value=0,
    max_value=1000000,
    value=50000,
    step=1000
)

fuel_type = st.selectbox(
    "Fuel Type",
    [
        "Petrol",
        "Diesel",
        "CNG",
        "LPG"
    ]
)

# ==========================
# Prediction
# ==========================

if st.button("Predict Price 🚀", use_container_width=True):

    input_data = pd.DataFrame({
        "name": [name],
        "company": [company],
        "year": [year],
        "kms_driven": [kms_driven],
        "fuel_type": [fuel_type]
    })

    try:

        prediction = pipe.predict(input_data)[0]

        # Prevent negative prediction
        prediction = max(0, prediction)

        st.success(
            f"💰 Estimated Car Price: ₹{prediction:,.0f}"
        )

    except Exception as e:

        st.error("❌ Prediction failed.")
        st.error(f"Details: {e}")

# ==========================
# Information
# ==========================

st.divider()

st.subheader("About the Model")

st.write(
    """
    This application predicts the estimated price of a used car
    using a Linear Regression machine learning model.

    The model uses:

    • Car Name
    • Company
    • Manufacturing Year
    • Kilometers Driven
    • Fuel Type

    The preprocessing and trained model are loaded from the saved
    LinearRegressionModel.pkl file.
    """
)

st.caption("Developed By Agrima Saxena | Machine Learning Project")