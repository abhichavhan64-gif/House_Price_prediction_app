import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Load the trained model
model_path = "model/house_price_model.pkl"

model = joblib.load(model_path)

st.title("🏠 House Price Prediction App")

st.write("Enter the house details to estimate the expected house price.")

# input
st.header("Enter House Details")

area = st.number_input("Area (Square Feet)", min_value=100,max_value=10000,value=1000)

bedrooms = st.number_input("Number of Bedrooms", min_value=1,max_value=10,value=3)

bathrooms = st.number_input("Number of Bathrooms", min_value=1,max_value=5,value=2)

floors = st.number_input("Number of Floors", min_value=1,max_value=5,value=1)

year_built = st.number_input("Year Built", min_value=1900, max_value=2024, value=2000)

# Location
location_downtown = st.checkbox("Location: Downtown")
location_rural = st.checkbox("Location: Rural")
location_suburban = st.checkbox("Location: Suburban")
location_urban = st.checkbox("Location: Urban")

# Condition
condition_excellent = st.checkbox("Condition: Excellent")
condition_fair = st.checkbox("Condition: Fair")
condition_good = st.checkbox("Condition: Good")
condition_poor = st.checkbox("Condition: Poor")

# Garage
garage_no = st.checkbox("Garage: No")
garage_yes = st.checkbox("Garage: Yes")

if st.button("predict price"):

    # Create a dataframe with the input values
    input_data = pd.DataFrame({
        "Area": [area],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms],
        "Floors": [floors],
        "year_built": [year_built],
        "location_downtown": [int(location_downtown)],
        "location_rural": [int(location_rural)],
        "location_suburban": [int(location_suburban)],
        "location_urban": [int(location_urban)],
        "condition_excellent": [int(condition_excellent)],
        "condition_fair": [int(condition_fair)],
        "condition_good": [int(condition_good)],
        "condition_poor": [int(condition_poor)],
        "garage_no": [int(garage_no)],
        "garage_yes": [int(garage_yes)]
    })

    # Ensure input columns match the training columns
    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # Make prediction
    prediction = model.predict(input_data)

    st.success(f"The predicted house price is: {prediction[0]}")

