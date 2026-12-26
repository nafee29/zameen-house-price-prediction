"""
House price prediction system (Task 5)
Enter area, bedrooms, bathrooms and location -> estimated house price.

Run:  streamlit run app.py
Needs models/house_price_model.joblib and models/model_info.json (made by the training notebook).
"""
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "models/house_price_model.joblib"
INFO_PATH = "models/model_info.json"
SQFT_PER_MARLA = 225


@st.cache_resource
def load():
    with open(INFO_PATH, encoding="utf-8") as f:
        return joblib.load(MODEL_PATH), json.load(f)


def fmt_pkr(x):
    if x >= 1e7:
        return f"PKR {x / 1e7:,.2f} crore"
    return f"PKR {x / 1e5:,.1f} lakh"


st.set_page_config(page_title="Islamabad House Price Predictor", page_icon="🏠")
model, info = load()

st.title("🏠 Islamabad House Price Predictor")
st.caption(f"{info['algorithm']} model trained on {info['n_listings']} Zameen.com listings in Islamabad.")

with st.form("house"):
    c1, c2 = st.columns([2, 1])
    area = c1.number_input("Area", min_value=1.0, max_value=5000.0, value=10.0, step=1.0)
    unit = c2.selectbox("Unit", ["Marla", "Kanal", "Sq. ft."])
    c3, c4 = st.columns(2)
    beds = c3.number_input("Bedrooms", min_value=1, max_value=15, value=4)
    baths = c4.number_input("Bathrooms", min_value=1, max_value=15, value=4)
    location = st.selectbox("Location", info["all_locations"],
                            index=info["all_locations"].index("DHA Defence") if "DHA Defence" in info["all_locations"] else 0)
    ptype = st.selectbox("Property type", info["property_types"],
                         index=info["property_types"].index("House") if "House" in info["property_types"] else 0)
    submitted = st.form_submit_button("Estimate price", type="primary")

if submitted:
    marla = {"Marla": area, "Kanal": area * 20, "Sq. ft.": area / SQFT_PER_MARLA}[unit]
    loc = location if location in info["known_locations"] else "Other"
    lat, lng = info["location_coords"].get(location, [np.nan, np.nan])
    row = pd.DataFrame([{"area_marla": marla, "bedrooms": beds, "bathrooms": baths, "loc_lat": lat, "loc_lng": lng,
                         "location_grp": loc, "property_type": ptype}])[info["inputs"]]
    price = float(model.predict(row)[0])
    st.success(f"### Estimated house price: {fmt_pkr(price)}")
    st.write(f"{marla:g} marla, {beds} bedrooms, {baths} bathrooms, {location} ({ptype})")
    if loc == "Other":
        st.info("This location has few listings in the data, so the estimate uses the average of small areas.")

m = info["test_metrics"]
st.caption(f"Accuracy on unseen test listings: R² {m['R2']:.2f}, typical error (MAE) {fmt_pkr(m['MAE'])}.")
