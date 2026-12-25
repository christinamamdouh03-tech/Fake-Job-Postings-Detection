import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fake Job Posting Detection", layout="wide")
st.title("Fake Job Posting Detection")
st.caption("Interactive app for project overview, insights, model evaluation, and prediction.")

page = st.sidebar.radio("Section", ["Overview & Insights", "Prediction", "Evaluation"])

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "..", "fake_job_model.pkl")
model = joblib.load(model_path)

if page == "Overview & Insights":
    st.subheader("Project Overview")
    st.write("This app demonstrates a binary classification workflow to flag potentially fraudulent job postings.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Rows", "17,880")
    col2.metric("Target", "fraudulent (0/1)")
    col3.metric("Model File", "Found" if os.path.exists(model_path) else "Missing")

    if os.path.exists("cleaned_data.csv"):
        df_clean = pd.read_csv("cleaned_data.csv")
        if "fraudulent" in df_clean.columns:
            st.bar_chart(df_clean["fraudulent"].value_counts())

elif page == "Prediction":
    st.subheader("Job Posting Prediction")
    title = st.text_input("Job Title", placeholder="e.g. Data Analyst")
    description = st.text_area("Job Description", height=120)
    salary_min = st.number_input("Minimum Salary (USD)", min_value=0, max_value=1000000, value=0, step=1000)
    salary_max = st.number_input("Maximum Salary (USD)", min_value=0, max_value=1000000, value=0, step=1000)

    if st.button("Predict"):
        if not title.strip() or not description.strip():
            st.warning("Please enter both a job title and a job description.")
        elif salary_max < salary_min:
            st.error("Maximum salary cannot be less than minimum salary.")
        elif not os.path.exists(model_path):
            st.error(f"Model file not found at {model_path}.")
        else:
            model = joblib.load(model_path)
            X_input = pd.DataFrame([{
                "title": title.strip(),
                "description": description.strip(),
                "salary_min": salary_min,
                "salary_max": salary_max,
            }])
            try:
                pred = model.predict(X_input)[0]
                st.success(f"Prediction: {'Fraudulent (Fake)' if int(pred) == 1 else 'Legitimate (Real)'}")
            except Exception as exc:
                st.error(f"Could not run prediction. Check feature columns expected by the model: {exc}")

else:
    st.subheader("Model Evaluation & Limitations")
    st.write("Because the dataset is imbalanced (~95% real, ~5% fake), accuracy alone is not enough.")
    st.write("Track Precision, Recall, F1-score, and Confusion Matrix on the held-out test set, and document threshold trade-offs.")
