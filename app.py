import streamlit as st
import pandas as pd

st.set_page_config(layout="wide")

st.title("Retail Intelligence & Sales Forecasting System")

df = pd.read_csv("retail_clean.csv.gz")

total_revenue = df["Revenue"].sum()
total_orders = df["Invoice"].nunique()
total_cust = df["Customer ID"].nunique()
total_units = df["Quantity"].sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Revenue", f"£{total_revenue:,.2f}")
col2.metric("Total Orders", f"{total_orders:,}")
col3.metric("Total Customers", f"{total_cust:,}")
col4.metric("Total Units Sold", f"{total_units:,}")

st.dataframe(df.head())

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly_revenue = df.groupby("YearMonth")["Revenue"].sum()

st.subheader("Monthly Revenue Trend")
st.line_chart(monthly_revenue)

df_products = df[~df["StockCode"].astype(str).isin(["M", "DOT", "POST"])]

top_products = df_products.groupby("StockCode")["Revenue"].sum().nlargest(10)

st.subheader("Top 10 Products by Revenue")
st.bar_chart(top_products)

product_revenue = df_products.groupby("StockCode")["Revenue"].sum().sort_values(ascending=False)

abc = product_revenue.to_frame()

abc["Cumulative Percentage"] = (
    abc["Revenue"].cumsum() / abc["Revenue"].sum() * 100
)

def classify(percentage):
    if percentage <= 80:
        return "A"
    elif percentage <= 95:
        return "B"
    else:
        return "C"

abc["ABC Category"] = abc["Cumulative Percentage"].apply(classify)

st.subheader("ABC Inventory Analysis")

st.bar_chart(abc["ABC Category"].value_counts().sort_index())

st.dataframe(abc)

pareto = abc["Cumulative Percentage"].reset_index(drop=True)

st.subheader("Pareto Analysis")
st.line_chart(pareto)

df_customers = df.dropna(subset=["Customer ID"])

reference_date = df_customers["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df_customers.groupby("Customer ID").agg(
    Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
    Frequency=("Invoice", "nunique"),
    Monetary=("Revenue", "sum")
)

rfm["R Score"] = pd.qcut(rfm["Recency"], 5, labels=[5,4,3,2,1])
rfm["F Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1,2,3,4,5])
rfm["M Score"] = pd.qcut(rfm["Monetary"], 5, labels=[1,2,3,4,5])

rfm["Total Score"] = rfm[["R Score", "F Score", "M Score"]].astype(int).sum(axis=1)

def segment_customer(score):
    if score >= 13:
        return "High Value"
    elif score >= 9:
        return "Medium Value"
    else:
        return "Low Value"

rfm["Customer Segment"] = rfm["Total Score"].apply(segment_customer)

st.subheader("RFM Customer Segmentation")
st.bar_chart(rfm["Customer Segment"].value_counts())
st.dataframe(rfm)

st.subheader("Machine Learning Model Performance")

model_performance = pd.DataFrame({
    "Model": ["Baseline", "Linear Regression", "Random Forest"],
    "MAE": [22056.70, 13317.60, 10048.16],
    "RMSE": [28182.13, 17068.90, 14743.13],
    "R²": [-0.3288, 0.5126, 0.6364]
})

st.dataframe(model_performance)

st.bar_chart(model_performance.set_index("Model")["MAE"])

st.success("Random Forest achieved the lowest prediction error.")

import joblib

loaded_model = joblib.load("retail_model.pkl")

st.subheader("Next-Day Revenue Forecast")

daily_revenue = df.groupby(
    df["InvoiceDate"].dt.normalize()
)["Revenue"].sum().asfreq("D").fillna(0)

# Exclude the potentially incomplete final day
daily_revenue = daily_revenue.iloc[:-1]

forecast_date = daily_revenue.index[-1] + pd.Timedelta(days=1)

features = pd.DataFrame({
    "Lag_1": [daily_revenue.iloc[-1]],
    "Lag_7": [daily_revenue.iloc[-7]],
    "Lag_30": [daily_revenue.iloc[-30]],
    "rolling_7": [daily_revenue.tail(7).mean()],
    "rolling_30": [daily_revenue.tail(30).mean()],
    "Year": [forecast_date.year],
    "Month": [forecast_date.month],
    "Day": [forecast_date.day],
    "Day of Week": [forecast_date.dayofweek]
})

if st.button("Generate Forecast"):
    forecast = loaded_model.predict(features)[0]
    st.metric("Predicted Revenue", f"£{forecast:,.2f}")
    st.write("Forecast date:", forecast_date.date())
