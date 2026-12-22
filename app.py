# Step 2: the web app. Run with: streamlit run app.py
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Layoff Risk Analyzer", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("data.csv")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


df = load_data()
saved = load_model()
model = saved["model"]

st.title("AI Layoff Risk Analyzer")
st.caption("Built on synthetic data for learning. It does not predict real layoffs.")

predict_tab, dashboard_tab = st.tabs(["Predict", "Dashboard"])

with predict_tab:
    left, right = st.columns(2)
    person = {}

    # Job roles depend on the industry, so ask for industry first
    person["Industry"] = left.selectbox("Industry", sorted(df["Industry"].unique()))
    roles = df[df["Industry"] == person["Industry"]]["Job_Role"].unique()
    person["Job_Role"] = right.selectbox("Job role", sorted(roles))

    # Make one input for every other column
    other = df.drop(columns=["Layoff_Risk", "Industry", "Job_Role"])
    for i, column in enumerate(other.columns):
        box = left if i % 2 == 0 else right
        label = column.replace("_", " ")
        if pd.api.types.is_numeric_dtype(other[column]):
            person[column] = box.slider(
                label,
                int(other[column].min()),
                int(other[column].max()),
                int(other[column].median()),
            )
        else:
            person[column] = box.selectbox(label, sorted(other[column].unique()))

    # Same column order as the training data
    row = pd.DataFrame([person])[df.drop(columns="Layoff_Risk").columns]
    result = model.predict(row)[0]
    chances = model.predict_proba(row)[0]

    st.subheader(f"Predicted layoff risk: {result}")
    st.bar_chart(pd.DataFrame({"Probability": chances}, index=model.classes_))

with dashboard_tab:
    st.metric("Model accuracy on test data", f"{saved['accuracy']:.1%}")

    group = st.selectbox("Compare risk by", ["Industry", "Job_Level", "Company_Size"])
    share = pd.crosstab(df[group], df["Layoff_Risk"], normalize="index") * 100
    st.write("Percentage of employees in each risk level")
    st.bar_chart(share[["Low", "Medium", "High"]])
