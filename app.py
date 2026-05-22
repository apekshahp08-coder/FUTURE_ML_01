import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from xgboost import XGBRegressor

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="Forecast",
     page_icon="📈",
    layout="wide"
)

# =========================================
# CUSTOM DARK UI
# =========================================

st.markdown(
    """
    <style>

    .main {
        background-color: #0B1020;
        color: white;
    }

    .stApp {
        background: linear-gradient(135deg, #0B1020, #111827);
    }

    h1, h2, h3 {
        color: white;
    }

    .metric-card {
        background: rgba(255,255,255,0.05);
        padding: 20px;
        border-radius: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0px 0px 20px rgba(0,255,255,0.15);
        text-align: center;
    }

    .sidebar .sidebar-content {
        background-color: #121A2E;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# =========================================
# HEADER
# =========================================

st.title("🚀 Sales & Demand Forecasting for Businesses")
st.markdown("### Professional Business Intelligence & Predictive Analytics System")
# =========================================
# LOAD DATA
# =========================================

@st.cache_data

def load_data():
    df = pd.read_csv("sales_data.csv")
    return df


df = load_data()

# =========================================
# DATA CLEANING
# =========================================

# Convert Date

df['Date'] = pd.to_datetime(df['Date'])

# Sort values

df = df.sort_values('Date')

# =========================================
# FEATURE ENGINEERING
# =========================================

# Time features

df['day'] = df['Date'].dt.day

df['month'] = df['Date'].dt.month

df['year'] = df['Date'].dt.year

df['weekday'] = df['Date'].dt.weekday

# Lag features

df['lag_1'] = df['Sales'].shift(1)

df['lag_7'] = df['Sales'].shift(7)

# Rolling mean
df['rolling_mean_7'] = df['Sales'].rolling(window=7).mean()

# Drop null values

df = df.dropna()

# =========================================
# INPUT FEATURES
# =========================================

X = df[[
    'day',
    'month',
    'year',
    'weekday',
    'lag_1',
    'lag_7',
    'rolling_mean_7'
]]

# Target

y = df['Sales']

# =========================================
# TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

# =========================================
# MODEL
# =========================================

model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

# Train model

model.fit(X_train, y_train)
# Predictions

predictions = model.predict(X_test)

# =========================================
# EVALUATION
# =========================================

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

# =========================================
# FUTURE FORECAST
# =========================================

future_days = 30

last_date = df['Date'].max()

future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=future_days
)

future_df = pd.DataFrame()
future_df['Date'] = future_dates

# Create future features

future_df['day'] = future_df['Date'].dt.day
future_df['month'] = future_df['Date'].dt.month
future_df['year'] = future_df['Date'].dt.year
future_df['weekday'] = future_df['Date'].dt.weekday

last_sales = df['Sales'].iloc[-1]

future_df['lag_1'] = last_sales
future_df['lag_7'] = last_sales
future_df['rolling_mean_7'] = df['Sales'].tail(7).mean()

future_X = future_df[[
    'day',
    'month',
    'year',
    'weekday',
    'lag_1',
    'lag_7',
    'rolling_mean_7'
]]

future_predictions = model.predict(future_X)

future_df['Predicted_Sales'] = future_predictions

# =========================================
# SIDEBAR
# =========================================

st.sidebar.title("⚡ Dashboard Controls")

forecast_days = st.sidebar.slider(
    "Forecast Days",
     min_value=7,
    max_value=90,
    value=30
)

# =========================================
# KPI SECTION
# =========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        f"""
        <div class='metric-card'>
        <h3>Total Sales</h3>
        <h1>{df['Sales'].sum():,.0f}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        f"""
        <div class='metric-card'>
        <h3>MAE Error</h3>
        <h1>{mae:.2f}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        f"""
        <div class='metric-card'>
        <h3>RMSE Error</h3>
        <h1>{rmse:.2f}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================================
# SALES TREND GRAPH
# =========================================

st.markdown("## 📊 Historical vs Forecasted Sales")
fig = go.Figure()

# Historical

fig.add_trace(
    go.Scatter(
        x=df['Date'],
        y=df['Sales'],
        mode='lines',
        name='Historical Sales',
        line=dict(width=4)
    )
)

# Forecast

fig.add_trace(
    go.Scatter(
        x=future_df['Date'],
        y=future_df['Predicted_Sales'],
        mode='lines',
        name='Forecasted Sales',
        line=dict(width=4, dash='dash')
    )
)
fig.update_layout(
    template='plotly_dark',
    height=600,
    paper_bgcolor='#0B1020',
    plot_bgcolor='#0B1020',
    title='AI Sales Forecasting Trend',
    font=dict(size=16)
)

st.plotly_chart(fig, use_container_width=True)

# =========================================
# MONTHLY ANALYSIS
# =========================================

st.markdown("## 📈 Monthly Sales Analysis")

monthly_sales = df.groupby('month')['Sales'].sum().reset_index()

bar_fig = px.bar(
    monthly_sales,
    x='month',
    y='Sales',
    template='plotly_dark',
    title='Monthly Revenue Distribution'
)

bar_fig.update_layout(
    paper_bgcolor='#0B1020',
    plot_bgcolor='#0B1020'
)

st.plotly_chart(bar_fig, use_container_width=True)

# =========================================
# BUSINESS INSIGHTS
# =========================================

st.markdown("## 🧠 AI Business Insights")

sales_growth = ((future_predictions[-1] - df['Sales'].iloc[-1]) /
                df['Sales'].iloc[-1]) * 100

if sales_growth > 0:
    st.success(
        f"Sales are predicted to increase by {sales_growth:.2f}% in the upcoming period."
    )
else:
    st.error(
        f"Sales may decline by {abs(sales_growth):.2f}% in the upcoming period."
    )

# =========================================
# DATA TABLE
# =========================================

st.markdown("## 📄 Forecast Data")

st.dataframe(future_df)

# =========================================
# DOWNLOAD BUTTON
# =========================================

csv = future_df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="⬇ Download Forecast CSV",
    data=csv,
    file_name='future_sales_forecast.csv',
    mime='text/csv'
)

# =========================================
# FOOTER
# =========================================

st.markdown("---")
