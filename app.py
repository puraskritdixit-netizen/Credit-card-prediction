
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="AI Credit Risk Analyzer",
    page_icon="💳",
    layout="wide"
)

MODEL_PATH = "models/credit_card_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Session state for prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
div[data-testid="stMetric"] {
    background: #1c2333;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("💳 AI Credit Risk Analyzer")
st.caption("Machine Learning Powered Loan Default Prediction System")

st.divider()

# Dashboard metrics
total = len(st.session_state.history)
defaults = sum(x["Prediction"] == "Default" for x in st.session_state.history)
safe = total - defaults

c1, c2, c3 = st.columns(3)

c1.metric("Total Predictions", total)
c2.metric("Predicted Defaults", defaults)
c3.metric("Lower Risk Predictions", safe)

st.divider()

# Applicant form
st.subheader("🔍 Applicant Risk Assessment")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Applicant Age", 18, 100, 25)
        income = st.number_input("Annual Income", min_value=1, value=50000)
        home = st.selectbox(
            "Home Ownership",
            ["MORTGAGE", "OTHER", "OWN", "RENT"]
        )
        employment = st.number_input(
            "Employment Length", 0.0, 100.0, 2.0
        )
        intent = st.selectbox(
            "Loan Intent",
            ["DEBTCONSOLIDATION", "EDUCATION",
             "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"]
        )

    with col2:
        grade = st.selectbox(
            "Loan Grade", ["A", "B", "C", "D", "E", "F", "G"]
        )
        amount = st.number_input("Loan Amount", min_value=1, value=10000)
        interest = st.number_input(
            "Interest Rate (%)", min_value=0.0, value=10.5
        )
        previous_default = st.selectbox(
            "Previous Default", ["N", "Y"]
        )
        history = st.number_input(
            "Credit History Length", min_value=0, value=3
        )

    submitted = st.form_submit_button(
        "Predict Loan Default Risk",
        use_container_width=True
    )

if submitted:

    if age < 18 or income <= 0 or amount <= 0:
        st.error("Please enter valid applicant information.")

    else:
        input_data = pd.DataFrame([{
            "person_age": age,
            "person_income": income,
            "person_home_ownership": home,
            "person_emp_length": employment,
            "loan_intent": intent,
            "loan_grade": grade,
            "loan_amnt": amount,
            "loan_int_rate": interest,
            "loan_percent_income": amount / income,
            "cb_person_default_on_file": previous_default,
            "cb_person_cred_hist_length": history
        }])

        prediction = int(model.predict(input_data)[0])

        probability = None
        if hasattr(model, "predict_proba"):
            probability = float(
                model.predict_proba(input_data)[0][
                    list(model.classes_).index(1)
                ]
            )

        result = {
            "Prediction": "Default" if prediction == 1 else "No Default",
            "Default Probability": (
                round(probability * 100, 2)
                if probability is not None else None
            )
        }

        st.session_state.history.append(result)

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ Higher Risk: Predicted Loan Default")
        else:
            st.success("✅ Lower Risk: No Loan Default Predicted")

        if probability is not None:
            st.metric(
                "Predicted Default Probability",
                f"{probability * 100:.2f}%"
            )

        st.info(
            "Experimental model prediction. "
            "Not a real lending decision."
        )

# Prediction history
st.divider()
st.subheader("📊 Prediction Analytics")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(history_df, use_container_width=True)

    chart_data = history_df["Prediction"].value_counts()
    st.bar_chart(chart_data)

    csv = history_df.to_csv(index=False)

    st.download_button(
        "Download Prediction History",
        data=csv,
        file_name="credit_risk_history.csv",
        mime="text/csv"
    )

else:
    st.info("No predictions recorded in this session yet.")


# MODEL EVALUATION DASHBOARD

st.divider()
st.title("📊 Model Performance Dashboard")

EVALUATION_PATH = "models/evaluation_results.pkl"

if os.path.exists(EVALUATION_PATH):

    results = joblib.load(EVALUATION_PATH)

    st.subheader("Model Evaluation Metrics")

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", f"{results['accuracy']:.2%}")
    c2.metric("Precision", f"{results['precision']:.2%}")
    c3.metric("Recall", f"{results['recall']:.2%}")

    c4, c5 = st.columns(2)

    c4.metric("F1 Score", f"{results['f1']:.2%}")
    c5.metric("ROC-AUC", f"{results['roc_auc']:.2%}")

    st.subheader("Confusion Matrix")

    cm = pd.DataFrame(
        results["confusion_matrix"],
        index=["Actual No Default", "Actual Default"],
        columns=["Predicted No Default", "Predicted Default"]
    )

    st.dataframe(cm, use_container_width=True)

    st.subheader("ROC Curve")

    roc_data = pd.DataFrame({
        "False Positive Rate": results["fpr"],
        "True Positive Rate": results["tpr"]
    })

    st.line_chart(
        roc_data,
        x="False Positive Rate",
        y="True Positive Rate"
    )

    st.subheader("Classification Report")

    report = pd.DataFrame(
        results["classification_report"]
    ).transpose()

    st.dataframe(report, use_container_width=True)

else:
    st.warning(
        "Evaluation results not found. "
        "Run the evaluation saving cell in base.ipynb first."
    )

# =====================================
# MODEL PERFORMANCE DASHBOARD
# =====================================

st.divider()
st.header("📊 Model Performance Dashboard")

evaluation_path = "models/evaluation_results.pkl"

if os.path.exists(evaluation_path):

    results = joblib.load(evaluation_path)

    st.subheader("Model Evaluation Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{results['accuracy']:.2%}")
    col2.metric("Precision", f"{results['precision']:.2%}")
    col3.metric("Recall", f"{results['recall']:.2%}")

    col4, col5 = st.columns(2)

    col4.metric("F1 Score", f"{results['f1']:.2%}")
    col5.metric("ROC-AUC", f"{results['roc_auc']:.2%}")

    st.subheader("Confusion Matrix")

    cm = pd.DataFrame(
        results["confusion_matrix"],
        index=["Actual No Default", "Actual Default"],
        columns=["Predicted No Default", "Predicted Default"]
    )

    st.dataframe(cm, use_container_width=True)

    st.subheader("ROC Curve")

    roc_data = pd.DataFrame({
        "False Positive Rate": results["fpr"],
        "True Positive Rate": results["tpr"]
    })

    st.line_chart(
        roc_data,
        x="False Positive Rate",
        y="True Positive Rate"
    )

    st.subheader("Classification Report")

    report = pd.DataFrame(
        results["classification_report"]
    ).transpose()

    st.dataframe(report, use_container_width=True)

else:
    st.error("Evaluation file not found.")
