import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="Coffee Demand Forecasting",
    layout="wide"
)

st.title("☕ Coffee Demand Forecasting Dashboard")

# -----------------------------
# LOAD DATA
# -----------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("coffee_sales.csv")
    return df

try:
    df = load_data()
except:
    st.error("coffee_sales.csv not found")
    st.stop()

# -----------------------------
# DATA PREPROCESSING
# -----------------------------

# Revenue column
df['Revenue'] = df['transaction_qty'] * df['unit_price']

# Hour extraction
df['Hour'] = pd.to_datetime(
    df['transaction_time'],
    format='%H:%M:%S'
).dt.hour

# Create synthetic day/month
np.random.seed(42)

df['Day'] = np.random.randint(1, 31, len(df))
df['Month'] = 1

# Encode categorical columns
store_encoder = LabelEncoder()
df['Store_Encoded'] = store_encoder.fit_transform(df['store_location'])

category_encoder = LabelEncoder()
df['Category_Encoded'] = category_encoder.fit_transform(df['product_category'])

# -----------------------------
# SIDEBAR
# -----------------------------

st.sidebar.header("Controls")

store_list = df['store_location'].unique()

selected_store = st.sidebar.selectbox(
    "Select Store",
    store_list
)

forecast_days = st.sidebar.slider(
    "Forecast Horizon (Days)",
    1,
    30,
    7
)

metric_option = st.sidebar.radio(
    "Select Metric",
    ['transaction_qty', 'Revenue']
)

# -----------------------------
# FILTER STORE DATA
# -----------------------------

store_df = df[df['store_location'] == selected_store]

# -----------------------------
# KPI SECTION
# -----------------------------

col1, col2, col3, col4 = st.columns(4)

avg_sales = round(store_df['transaction_qty'].mean(), 2)

total_revenue = round(store_df['Revenue'].sum(), 2)

peak_hour = store_df.groupby('Hour')['transaction_qty'].sum().idxmax()

col1.metric("Average Sales", avg_sales)

col2.metric(
    "Total Revenue",
    f"${total_revenue:,.2f}"
)

col3.metric(
    "Peak Hour",
    f"{peak_hour}:00"
)

col4.metric(
    "Forecast Horizon",
    f"{forecast_days} Days"
)

# -----------------------------
# MODEL TRAINING
# -----------------------------

features = [
    'Hour',
    'Day',
    'Month',
    'Store_Encoded',
    'Category_Encoded'
]

X = df[features]

y = df[metric_option]

split_index = int(len(df) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

model = GradientBoostingRegressor()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# -----------------------------
# METRICS
# -----------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

forecast_accuracy = max(
    0,
    100 - (mae / y_test.mean()) * 100
)

# -----------------------------
# MODEL EVALUATION
# -----------------------------

st.subheader("📊 Model Evaluation")

m1, m2, m3 = st.columns(3)

m1.metric(
    "MAE",
    round(mae, 2)
)

m2.metric(
    "RMSE",
    round(rmse, 2)
)

m3.metric(
    "Forecast Accuracy",
    f"{round(forecast_accuracy,2)}%"
)

# -----------------------------
# HOURLY DEMAND TREND
# -----------------------------

st.subheader("📈 Hourly Demand Trend")

hourly_sales = store_df.groupby('Hour')[metric_option].sum().reset_index()

fig1 = px.line(
    hourly_sales,
    x='Hour',
    y=metric_option,
    title='Hourly Demand Forecast'
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# -----------------------------
# STORE COMPARISON
# -----------------------------

st.subheader("🏪 Store Comparison")

store_comparison = df.groupby('store_location')[metric_option].sum().reset_index()

fig2 = px.bar(
    store_comparison,
    x='store_location',
    y=metric_option,
    color='store_location'
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# -----------------------------
# PRODUCT CATEGORY ANALYSIS
# -----------------------------

st.subheader("☕ Product Category Analysis")

category_sales = store_df.groupby(
    'product_category'
)[metric_option].sum().reset_index()

fig3 = px.pie(
    category_sales,
    names='product_category',
    values=metric_option
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# -----------------------------
# HEATMAP
# -----------------------------

st.subheader("🔥 Hourly Demand Heatmap")

heatmap_data = store_df.pivot_table(
    values='transaction_qty',
    index='Hour',
    columns='product_category',
    aggfunc='sum'
).fillna(0)

fig4 = px.imshow(
    heatmap_data,
    aspect='auto'
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

# -----------------------------
# CONFIDENCE INTERVAL
# -----------------------------

st.subheader("📉 Confidence Interval Visualization")

forecast_df = pd.DataFrame({
    'Actual': y_test.values[:100],
    'Predicted': predictions[:100]
})

forecast_df['Upper'] = forecast_df['Predicted'] + rmse
forecast_df['Lower'] = forecast_df['Predicted'] - rmse

fig5 = px.line(
    forecast_df[['Actual', 'Predicted']]
)

st.plotly_chart(
    fig5,
    use_container_width=True
)

st.success("Dashboard Loaded Successfully")