# 📉 Customer Churn Prediction

A Streamlit app that estimates whether a telecom customer is likely to leave.


🔗 **Live Demo:** [Vercel](https://customer-churn-prediction-22yw-seven.vercel.app/) · [Streamlit](https://customer-churn-prediction-5ffgf4f7plvvnprbdkdnkz.streamlit.app/)

## 🧠 Model
- Logistic Regression in a scikit-learn pipeline, with balanced class weights
- Inputs: tenure, monthly charges, contract, internet service, payment method, online security, tech support, paperless billing
- Data: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), 7,043 customers

## 📊 Results (test set of 1,409 customers)
| Metric | Score |
|---|---|
| Churn recall | 0.80 |
| Churn precision | 0.50 |
| Churn F1 | 0.62 |
| ROC AUC | 0.83 (5-fold CV on training data: 0.84) |
| Accuracy | 73.7% (predicting "no churn" for everyone: 73.5%) |

The model is tuned to catch more churners, so it also raises more false alarms.
The risk score is not a calibrated probability.

## 🔎 Explanations
The app lists the inputs that contributed most to each score.

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
To retrain: `python train.py`
