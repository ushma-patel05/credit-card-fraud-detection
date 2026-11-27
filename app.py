
import streamlit as st
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.caption("Machine Learning Based Transaction Monitoring")

# Load files
@st.cache_resource
def load_model():
    return joblib.load("models/fraud_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("data/creditcard.csv")

model = load_model()
df = load_data()

with open("models/metrics.json") as f:
    metrics = json.load(f)

# Predictions
predictions = model.predict(df.drop("Class", axis=1))

df["Predicted_Class"] = predictions

# Dashboard metrics
total = len(df)
fraud = int((df["Predicted_Class"] == 1).sum())
legitimate = total - fraud
fraud_rate = (fraud / total) * 100

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Transactions", f"{total:,}")
c2.metric("Fraud Detected", f"{fraud:,}")
c3.metric("Legitimate", f"{legitimate:,}")
c4.metric("Fraud Rate", f"{fraud_rate:.2f}%")

st.divider()

# Transaction distribution
st.subheader("Transaction Distribution")

fig, ax = plt.subplots(figsize=(8, 4))
sns.countplot(
    data=df,
    x="Predicted_Class",
    hue="Predicted_Class",
    palette=["#2ecc71", "#e74c3c"],
    legend=False,
    ax=ax
)
ax.set_xticks([0, 1], ["Legitimate", "Fraud"])
ax.set_xlabel("Predicted Transaction")
ax.set_ylabel("Number of Transactions")
st.pyplot(fig)
plt.close(fig)

# Actual vs predicted
st.subheader("Actual vs Predicted Transactions")

confusion = pd.crosstab(
    df["Class"],
    df["Predicted_Class"],
    rownames=["Actual"],
    colnames=["Predicted"]
)

st.dataframe(confusion, use_container_width=True)

# Model performance
st.subheader("Model Performance")

st.write("Best Model:", metrics["best_model"])

performance = pd.DataFrame(
    metrics["results"]
).T

st.dataframe(performance, use_container_width=True)

fig, ax = plt.subplots(figsize=(8, 4))
performance[["precision", "recall", "f1_score"]].plot(
    kind="bar", ax=ax
)
ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.set_title("Classification Model Comparison")
plt.xticks(rotation=0)
st.pyplot(fig)
plt.close(fig)

# Fraud transaction details
st.subheader("Detected Fraudulent Transactions")

fraud_data = df[df["Predicted_Class"] == 1]

st.dataframe(
    fraud_data.head(100),
    use_container_width=True
)

# Single transaction prediction
st.subheader("Test a Transaction")

st.info(
    "Enter the transaction's original dataset feature values. "
    "V1 to V28 are transformed features."
)

with st.form("prediction_form"):
    sample_index = st.selectbox(
        "Select a transaction to test",
        df.index[:1000]
    )
    submitted = st.form_submit_button("Predict Transaction")

if submitted:
    sample = df.loc[[sample_index]].drop(
        columns=["Class", "Predicted_Class"]
    )
    prediction = model.predict(sample)[0]

    if prediction == 1:
        st.error("⚠️ Potential Fraudulent Transaction")
    else:
        st.success("✅ Legitimate Transaction")

st.caption(
    "Educational project | Predictions are not financial advice."
)
