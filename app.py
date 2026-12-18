import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocess import RAW_COLUMNS  # also needed so joblib can load the saved pipeline

HERE = Path(__file__).parent
MEDIAN_ERROR = 0.117  # median absolute % error of the model on the test set (report, Section 6)

st.set_page_config(page_title="Melbourne House Price Predictor", page_icon="🏠")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "model.joblib")  # loaded once, never retrained


@st.cache_data
def load_info():
    return json.loads((HERE / "app_info.json").read_text())


model = load_model()
info = load_info()
regions = sorted(info["regions"])
councils = ["Unknown"] + [c for c in info["council_areas"] if c != "Unknown"]
methods = {"S": "S - sold", "SP": "SP - sold prior", "PI": "PI - passed in",
           "VB": "VB - vendor bid", "SA": "SA - sold after auction"}
types = {"h": "House", "t": "Townhouse", "u": "Unit / apartment"}

# ---- example sales (real sales from the test set) -----------------------------------
EXAMPLES = {
    "Example 1: unit near the centre": dict(
        type="u", method="S", region="Northern Metropolitan", council="Melbourne",
        rooms=2, bedrooms=2, bathrooms=1, car=1, land=0, ba_known=True, ba=83,
        yb_known=True, yb=2002, dist=1.9, year=2016, month=5,
        lat=-37.8091, lon=144.952, count=2230),
    "Example 2: family house": dict(
        type="h", method="S", region="Northern Metropolitan", council="Moreland",
        rooms=3, bedrooms=3, bathrooms=2, car=3, land=470, ba_known=True, ba=152,
        yb_known=True, yb=1920, dist=5.2, year=2016, month=9,
        lat=-37.7788, lon=144.9688, count=11918),
    "Example 3: luxury house (weak spot)": dict(
        type="h", method="S", region="Southern Metropolitan", council="Boroondara",
        rooms=6, bedrooms=6, bathrooms=6, car=3, land=1334, ba_known=True, ba=365,
        yb_known=True, yb=1890, dist=5.6, year=2016, month=8,
        lat=-37.8029, lon=145.0267, count=10331),
}
DEFAULT = dict(type="h", method="S", region="Northern Metropolitan", council="Unknown",
               rooms=3, bedrooms=3, bathrooms=1, car=1, land=400, ba_known=False, ba=120,
               yb_known=False, yb=1970, dist=10.0, year=2017, month=6)
KEYS = list(DEFAULT) + ["lat", "lon", "count"]


def region_defaults(region):
    r = info["regions"][region]
    return dict(lat=r["lat"], lon=r["lon"], count=r["count"])


def set_values(values):
    for k, v in values.items():
        st.session_state[k] = v


def on_region_change():
    set_values(region_defaults(st.session_state["region"]))


if "type" not in st.session_state:
    set_values({**DEFAULT, **region_defaults(DEFAULT["region"])})


def build_input():
    s = st.session_state
    return pd.DataFrame([{
        "Type": s["type"], "Method": s["method"], "Regionname": s["region"],
        "CouncilArea": s["council"], "Rooms": s["rooms"], "Bedroom2": s["bedrooms"],
        "Bathroom": s["bathrooms"], "Car": s["car"], "Landsize": s["land"],
        "BuildingArea": s["ba"] if s["ba_known"] else np.nan,
        "YearBuilt": s["yb"] if s["yb_known"] else np.nan,
        "Distance": s["dist"], "Propertycount": s["count"], "Lattitude": s["lat"],
        "Longtitude": s["lon"], "SaleYear": s["year"], "SaleMonth": s["month"],
    }])[RAW_COLUMNS]


# ---- page -----------------------------------------------------------------------------
st.title("🏠 Melbourne House Price Predictor")
st.write("Enter the details of a property sold in Melbourne to predict its sale price in "
         "Australian dollars. The model was trained on 10,864 real sales from 2016-2017.")

st.caption("Quick examples (real sales): fill the form with one click")
cols = st.columns(len(EXAMPLES))
for col, (name, vals) in zip(cols, EXAMPLES.items()):
    col.button(name, on_click=set_values, args=(vals,))

st.subheader("Property")
c1, c2 = st.columns(2)
c1.selectbox("Property type", list(types), format_func=types.get, key="type")
c2.selectbox("Sale method", list(methods), format_func=methods.get, key="method")
c1.number_input("Rooms", 1, 10, key="rooms")
c2.number_input("Bedrooms", 0, 10, key="bedrooms")
c1.number_input("Bathrooms", 1, 8, key="bathrooms")
c2.number_input("Car spaces", 0, 10, key="car")
c1.number_input("Land size (m²)", 0, 5000, step=10, key="land",
                help="Use 0 for units and apartments without their own land.")
c2.checkbox("I know the building area", key="ba_known")
c2.number_input("Building area (m²)", 10, 1000, key="ba", disabled=not st.session_state["ba_known"])
c1.checkbox("I know the year built", key="yb_known")
c1.number_input("Year built", 1850, 2018, key="yb", disabled=not st.session_state["yb_known"])

st.subheader("Location and date")
c3, c4 = st.columns(2)
c3.selectbox("Region", regions, key="region", on_change=on_region_change)
c4.number_input("Distance to the city centre (km)", 0.0, 50.0, step=0.5, key="dist")
c3.selectbox("Council area", councils, key="council")
c4.selectbox("Year of sale", [2016, 2017], key="year")
c3.slider("Month of sale", 1, 12, key="month")
with st.expander("Advanced: coordinates and suburb size (filled in automatically from the region)"):
    st.number_input("Latitude", -39.0, -36.0, format="%.4f", key="lat")
    st.number_input("Longitude", 143.0, 147.0, format="%.4f", key="lon")
    st.number_input("Properties in the suburb", 0, 30000, key="count")

if st.button("Predict", type="primary"):
    price = float(model.predict(build_input())[0])
    st.success(f"Predicted price: {price:,.0f} AUD")
    low, high = price * (1 - MEDIAN_ERROR), price * (1 + MEDIAN_ERROR)
    st.write(f"Typical range: about **{low:,.0f} - {high:,.0f} AUD** "
             f"(the model's median error on unseen sales is {MEDIAN_ERROR:.1%}).")
    if price > 2_000_000 or st.session_state["land"] > 2000:
        st.warning("Expensive homes (above 2 million AUD) are the model's weak spot: on the "
                   "test set it underestimated them by about 436,000 AUD on average.")

with st.expander("About the model"):
    m = info["metrics"]
    st.write(
        "**Model:** Support Vector Regression (RBF kernel, C = 10) trained on the logarithm "
        "of the price, together with all preprocessing steps (missing values, encoding, "
        "scaling) in one saved scikit-learn pipeline.\n\n"
        f"**Score on 2,716 unseen sales:** R² = {m['r2']:.3f}, RMSE = {m['rmse']:,.0f} AUD, "
        f"MAE = {m['mae']:,.0f} AUD. The linear baseline had an RMSE of 327,897 AUD.\n\n"
        "**Limits:** trained on 2016-2017 sales only; least reliable for very expensive "
        "houses, and when the building area or year built is unknown (the model then uses "
        "a typical value for the property type).")
