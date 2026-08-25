import os
import streamlit as st
import pandas as pd
import joblib

from supabase import create_client, Client

# ---------------------------------
# PAGE CONFIG
# ---------------------------------

st.set_page_config(
    page_title="Liver Patient Prediction",
    layout="centered"
)

st.title("Liver Patient Prediction")

# ---------------------------------
# SUPABASE CONFIG
# ---------------------------------

SUPABASE_URL = "https://omhtbrhspdqtjmippxfu.supabase.co"

SUPABASE_KEY = "sb_publishable_Ya1jM2z2x8eWSqGc5LCFpw_TCvvIA_T"

TABLE_NAME = "inferencetable"

# ---------------------------------
# CONNECT TO SUPABASE
# ---------------------------------

supabase: Client = create_client(
    SUPABASE_URL,
    SUPABASE_KEY
)

# ---------------------------------
# LOAD MODEL
# ---------------------------------

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "liver_model.pkl")

model = joblib.load(MODEL_PATH)

# ---------------------------------
# FETCH RECORDS
# ---------------------------------

try:

    response = supabase.table(TABLE_NAME).select("*").execute()

    data = response.data

    if len(data) == 0:
        st.warning("No records found")
        st.stop()

    df = pd.DataFrame(data)

except Exception as e:
    st.error(str(e))
    st.stop()

# ---------------------------------
# SELECT RECORD
# ---------------------------------

record_ids = df["id"].tolist()

selected_id = st.selectbox(
    "Select Patient ID",
    record_ids
)

# ---------------------------------
# GET SELECTED RECORD
# ---------------------------------

# Convert ids to same datatype
df["id"] = df["id"].astype(str)

selected_id = str(selected_id)

filtered_df = df[df["id"] == selected_id]

if filtered_df.empty:

    st.error("Record not found")

else:

    record = filtered_df.iloc[0]

    st.subheader("Patient Record")
    # Remove target column from display
    display_record = record.drop(labels=["is_patient"])
    st.json(display_record.to_dict())

# ---------------------------------
# PREDICT BUTTON
# ---------------------------------

if st.button("Predict"):

    try:

        # Encode gender
        gender_value = 1 if record["gender"] == "Male" else 0

        # Prepare input data
        # Column names/order must match liverpatient_training.py's
        # X = df.drop("is_patient", axis=1) exactly - passing a named
        # DataFrame (instead of a plain list) makes sklearn raise if
        # they ever drift apart, instead of silently mispredicting.
        new_data = pd.DataFrame([{
            "age": record["age"],
            "gender": gender_value,
            "tot_bilirubin": record["tot_bilirubin"],
            "direct_bilirubin": record["direct_bilirubin"],
            "tot_proteins": record["tot_proteins"],
            "albumin": record["albumin"],
            "ag_ratio": record["ag_ratio"],
            "sgpt": record["sgpt"],
            "sgot": record["sgot"],
            "alkphos": record["alkphos"]
        }])

        # Predict
        prediction = model.predict(new_data)

        st.subheader("Prediction Result")

        # 1 = Liver Patient
        # 0 = Not Liver Patient

        if prediction[0] == 1:

            st.markdown(
                """
                <div style="
                    background-color:#ff4b4b;
                    padding:25px;
                    border-radius:10px;
                    text-align:center;
                    font-size:32px;
                    font-weight:bold;
                    color:white;
                ">
                    ⚠ Liver Patient Detected
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div style="
                    background-color:#28a745;
                    padding:25px;
                    border-radius:10px;
                    text-align:center;
                    font-size:32px;
                    font-weight:bold;
                    color:white;
                ">
                    ✔ Not a Liver Patient
                </div>
                """,
                unsafe_allow_html=True
                )

    except Exception as e:

        st.error(str(e))