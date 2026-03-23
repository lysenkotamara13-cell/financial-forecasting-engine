# Financial Forecasting Engine

Upload historical revenue or expense data (or use built-in sample data) and generate forecasts using multiple statistical methods with scenario planning overlays.

Built with Python, Streamlit, Pandas, Plotly, and statsmodels.

## Features

- **Multiple forecast methods**: Linear trend, exponential smoothing, moving average
- **Scenario planning**: Best / Base / Worst case with configurable growth assumptions
- **Confidence intervals**: Statistical bounds on forecast projections
- **Interactive controls**: Adjust forecast horizon, methods, and scenario parameters
- **Export**: Download forecast results as CSV

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Live Demo

[View on Streamlit Cloud](https://financial-forecasting-engine.streamlit.app)
