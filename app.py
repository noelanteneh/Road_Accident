import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/accident_model.pkl")
columns = joblib.load("models/columns.pkl")

st.title("Road Accident Severity Predictor")
st.write("Enter the details of an accident to see how likely it is to be serious or fatal.")


def options(name):
    return [c.replace(name + "_", "") for c in columns if c.startswith(name + "_")]

hour = st.slider("Hour of the day", 0, 23, 12)
vehicles = st.number_input("Number of vehicles involved", 1, 10, 2)
casualties = st.number_input("Number of casualties", 1, 10, 1)

choices = {}
for name in ["Day_of_week", "Light_conditions", "Weather_conditions", "Type_of_collision",
             "Cause_of_accident", "Age_band_of_driver", "Type_of_vehicle", "Road_surface_type"]:
    choices[name] = st.selectbox(name.replace("_", " "), options(name))

if st.button("Predict"):
    row = pd.DataFrame(0, index=[0], columns=columns)
    row["Hour"] = hour
    row["Number_of_vehicles_involved"] = vehicles
    row["Number_of_casualties"] = casualties
    for name, value in choices.items():
        row[name + "_" + value] = 1

    chance = model.predict_proba(row)[0][1]
    if model.predict(row)[0] == 1:
        st.error(f"Predicted: Serious or Fatal ")
    else:
        st.success(f"Predicted: Slight Injury")
