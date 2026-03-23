import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import io

st.set_page_config(
    page_title="Financial Forecasting Engine",
    page_icon="🔮",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

@st.cache_data
def generate_sample_revenue(months: int = 36):
    np.random.seed(21)
    dates = pd.date_range("2023-01-01", periods=months, freq="MS")
    trend = np.linspace(800_000, 1_600_000, months)
    seasonality = 80_000 * np.sin(np.linspace(0, 6 * np.pi, months))
    noise = np.random.normal(0, 30_000, months)
    revenue = trend + seasonality + noise
    return pd.DataFrame({"date": dates, "revenue": revenue})


@st.cache_data
def generate_sample_expenses(months: int = 36):
    np.random.seed(33)
    dates = pd.date_range("2023-01-01", periods=months, freq="MS")
    trend = np.linspace(500_000, 900_000, months)
    noise = np.random.normal(0, 20_000, months)
    expenses = trend + noise
    return pd.DataFrame({"date": dates, "expenses": expenses})


# ---------------------------------------------------------------------------
# Forecasting methods
# ---------------------------------------------------------------------------

def forecast_linear(values: np.ndarray, periods: int):
    x = np.arange(len(values))
    coeffs = np.polyfit(x, values, 1)
    future_x = np.arange(len(values), len(values) + periods)
    forecast = np.polyval(coeffs, future_x)

    residuals = values - np.polyval(coeffs, x)
    std = residuals.std()

    return forecast, forecast - 1.96 * std, forecast + 1.96 * std


def forecast_moving_average(values: np.ndarray, periods: int, window: int = 6):
    ma = values[-window:].mean()
    trend = (values[-1] - values[-window]) / window if window > 1 else 0
    forecast = np.array([ma + trend * (i + 1) for i in range(periods)])

    residuals = []
    for i in range(window, len(values)):
        pred = values[i - window:i].mean()
        residuals.append(values[i] - pred)
    std = np.std(residuals) if residuals else values.std()

    return forecast, forecast - 1.96 * std, forecast + 1.96 * std


def forecast_exp_smoothing(values: np.ndarray, periods: int):
    try:
        seasonal_periods = min(12, len(values) // 2)
        if seasonal_periods < 2:
            seasonal_periods = None
            model = ExponentialSmoothing(
                values, trend="add", seasonal=None
            ).fit(optimized=True)
        else:
            model = ExponentialSmoothing(
                values, trend="add", seasonal="add",
                seasonal_periods=seasonal_periods
            ).fit(optimized=True)
        result = model.forecast(periods)
        forecast = np.array(result)

        fitted = model.fittedvalues
        residuals = values[len(values) - len(fitted):] - fitted
        std = residuals.std()

        return forecast, forecast - 1.96 * std, forecast + 1.96 * std
    except Exception:
        return forecast_linear(values, periods)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("🔮 Financial Forecasting Engine")
st.caption("Generate forecasts with scenario planning using multiple statistical methods")

with st.sidebar:
    st.header("Data Source")
    data_source = st.radio("Choose data", ["Sample Revenue", "Sample Expenses", "Upload CSV"])

    st.divider()
    st.header("Forecast Settings")
    forecast_months = st.slider("Forecast horizon (months)", 3, 24, 12)
    method = st.selectbox("Method", ["Exponential Smoothing", "Linear Trend", "Moving Average"])

    st.divider()
    st.header("Scenario Adjustments")
    st.caption("Applied on top of the base forecast")
    best_case_pct = st.slider("Best case growth (%)", 0, 30, 10)
    worst_case_pct = st.slider("Worst case decline (%)", -30, 0, -10)

    st.divider()
    st.markdown("**Built by [Tamara Golubov](https://github.com/lysenkotamara13-cell)**")


if data_source == "Upload CSV":
    uploaded = st.file_uploader(
        "Upload CSV with columns: date, value",
        type=["csv"],
    )
    if uploaded:
        df_raw = pd.read_csv(uploaded, parse_dates=["date"])
        value_col = [c for c in df_raw.columns if c != "date"][0]
    else:
        st.info("Upload a CSV with a `date` column and a numeric column, or choose sample data.")
        st.stop()
elif data_source == "Sample Revenue":
    df_raw = generate_sample_revenue()
    value_col = "revenue"
else:
    df_raw = generate_sample_expenses()
    value_col = "expenses"

df_raw = df_raw.sort_values("date").reset_index(drop=True)
values = df_raw[value_col].values

# --- Run forecast ---
if method == "Linear Trend":
    fc, fc_lower, fc_upper = forecast_linear(values, forecast_months)
elif method == "Moving Average":
    fc, fc_lower, fc_upper = forecast_moving_average(values, forecast_months)
else:
    fc, fc_lower, fc_upper = forecast_exp_smoothing(values, forecast_months)

future_dates = pd.date_range(df_raw["date"].iloc[-1] + pd.DateOffset(months=1), periods=forecast_months, freq="MS")

best_case = fc * (1 + best_case_pct / 100)
worst_case = fc * (1 + worst_case_pct / 100)

# --- KPIs ---
latest_val = values[-1]
fc_end = fc[-1]
fc_growth = ((fc_end - latest_val) / latest_val) * 100

cols = st.columns(4)
with cols[0]:
    st.metric("Current", f"${latest_val:,.0f}")
with cols[1]:
    st.metric(f"Forecast (Month {forecast_months})", f"${fc_end:,.0f}", f"{fc_growth:+.1f}%")
with cols[2]:
    st.metric("Best Case", f"${best_case[-1]:,.0f}")
with cols[3]:
    st.metric("Worst Case", f"${worst_case[-1]:,.0f}")

st.divider()

# --- Main forecast chart ---
st.subheader("Forecast Projection")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=df_raw["date"], y=values,
    name="Historical", mode="lines",
    line=dict(color="#3b82f6", width=2),
))

fig.add_trace(go.Scatter(
    x=future_dates, y=fc,
    name=f"Base Forecast ({method})", mode="lines",
    line=dict(color="#8b5cf6", width=2, dash="dash"),
))

fig.add_trace(go.Scatter(
    x=list(future_dates) + list(future_dates[::-1]),
    y=list(fc_upper) + list(fc_lower[::-1]),
    fill="toself",
    fillcolor="rgba(139,92,246,0.1)",
    line=dict(color="rgba(0,0,0,0)"),
    name="95% Confidence",
    showlegend=True,
))

fig.add_trace(go.Scatter(
    x=future_dates, y=best_case,
    name=f"Best Case (+{best_case_pct}%)", mode="lines",
    line=dict(color="#22c55e", width=1.5, dash="dot"),
))

fig.add_trace(go.Scatter(
    x=future_dates, y=worst_case,
    name=f"Worst Case ({worst_case_pct}%)", mode="lines",
    line=dict(color="#ef4444", width=1.5, dash="dot"),
))

fig.update_layout(
    margin=dict(l=0, r=0, t=10, b=0),
    height=450,
    yaxis_title="$",
    legend=dict(orientation="h", y=-0.12),
    hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

# --- Scenario comparison ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Cumulative Forecast by Scenario")
    cum_base = np.cumsum(fc)
    cum_best = np.cumsum(best_case)
    cum_worst = np.cumsum(worst_case)

    fig_cum = go.Figure()
    fig_cum.add_trace(go.Scatter(x=future_dates, y=cum_base, name="Base", line=dict(color="#8b5cf6")))
    fig_cum.add_trace(go.Scatter(x=future_dates, y=cum_best, name="Best", line=dict(color="#22c55e")))
    fig_cum.add_trace(go.Scatter(x=future_dates, y=cum_worst, name="Worst", line=dict(color="#ef4444")))
    fig_cum.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=350, yaxis_title="Cumulative $", legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig_cum, use_container_width=True)

with col2:
    st.subheader("Month-over-Month Growth Rate")
    mom_growth = np.diff(fc) / fc[:-1] * 100
    fig_mom = go.Figure(go.Bar(
        x=future_dates[1:],
        y=mom_growth,
        marker_color=["#22c55e" if g >= 0 else "#ef4444" for g in mom_growth],
    ))
    fig_mom.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=350, yaxis_title="MoM Growth %")
    st.plotly_chart(fig_mom, use_container_width=True)

# --- Forecast table ---
with st.expander("View forecast data"):
    fc_df = pd.DataFrame({
        "Date": future_dates,
        "Base Forecast": fc,
        "Best Case": best_case,
        "Worst Case": worst_case,
        "Lower Bound (95%)": fc_lower,
        "Upper Bound (95%)": fc_upper,
    })
    st.dataframe(fc_df.style.format({
        "Base Forecast": "${:,.0f}",
        "Best Case": "${:,.0f}",
        "Worst Case": "${:,.0f}",
        "Lower Bound (95%)": "${:,.0f}",
        "Upper Bound (95%)": "${:,.0f}",
    }), use_container_width=True, hide_index=True)

    csv_buf = io.StringIO()
    fc_df.to_csv(csv_buf, index=False)
    st.download_button("Download Forecast CSV", csv_buf.getvalue(), "forecast.csv", "text/csv")

# --- Historical data ---
with st.expander("View historical data"):
    st.dataframe(df_raw.style.format({value_col: "${:,.0f}"}), use_container_width=True, hide_index=True)
