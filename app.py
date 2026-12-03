import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉")
st.title("📉 Customer Churn Prediction")
st.write("Enter customer details to estimate the risk of churn.")


@st.cache_resource
def load_model():
    return joblib.load("churn_pipeline.pkl")


model = load_model()

tenure = st.slider("Tenure (months)", 0, 72, 10)
monthly = st.number_input("Monthly charges", 18.0, 120.0, 70.0)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
payment = st.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)

if internet == "No":
    security = support = "No internet service"
else:
    security = st.selectbox("Online security", ["No", "Yes"])
    support = st.selectbox("Tech support", ["No", "Yes"])

paperless = st.selectbox("Paperless billing", ["Yes", "No"])

if st.button("Predict"):
    customer = pd.DataFrame([{
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "Contract": contract,
        "InternetService": internet,
        "PaymentMethod": payment,
        "OnlineSecurity": security,
        "TechSupport": support,
        "PaperlessBilling": paperless,
    }])

    score = float(model.predict_proba(customer)[0, 1])

    if score >= 0.5:
        st.error("HIGH RISK: this customer is likely to churn. Consider a retention offer.")
    else:
        st.success("LOW RISK: this customer is likely to stay.")
    st.metric("Churn risk score", f"{score * 100:.0f} / 100")
    st.progress(score)

    # Contribution of each input to this score (logistic regression)
    prep = model.named_steps["prep"]
    values = prep.transform(customer)
    values = values.toarray() if hasattr(values, "toarray") else values
    effects = pd.Series(
        values[0] * model.named_steps["model"].coef_[0],
        index=[n.split("__")[1] for n in prep.get_feature_names_out()],
    )
    top = effects[effects.abs() > 0].sort_values(key=abs, ascending=False).head(4)

    st.subheader("Main factors in this score")
    for name, effect in top.items():
        direction = "raises" if effect > 0 else "lowers"
        st.write(f"- **{name.replace('_', ': ')}** {direction} the risk score")

    st.caption("This is a model estimate from a public sample dataset, not a certainty.")
