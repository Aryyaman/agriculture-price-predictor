# Functional Specification Document: Agriculture Price Predictor

## 1. Introduction
The Agriculture Price Predictor is a web-based application designed to forecast the prices of agricultural commodities using historical data and machine learning models. The system aids stakeholders (farmers, buyers, and administrators) in making informed decisions about buying, selling, or holding commodities by predicting price trends based on market location, supply (quantity), seasonality, and past price momentum.

## 2. User Roles
The application supports two primary user roles with distinct permissions:
- **Admin**: Has full access to the system. Can upload datasets, trigger model retraining, view technical evaluations, access live data streams, and compare multiple predictive models.
- **Customer**: Has restricted access focused purely on end-user utility. Can only view the "Forecast & Advice" dashboard to see next-period forecasts and actionable recommendations.

## 3. Key Features and Functionality

### 3.1 Authentication
- **Login System**: Secure access requiring an email and password. Routes users to the appropriate dashboard based on their role (Admin vs. Customer).

### 3.2 Data Management (Admin Only)
- **Data Simulation**: Automatically generates realistic historical price data considering seasonality, supply-demand mechanics, and AR(1) price momentum if real data is unavailable.
- **CSV Upload**: Allows admins to upload real historical market data (columns: Date, Commodity, Market, Quantity, Price). The system validates the schema, processes the data, and dynamically adjusts the available commodities and markets.
- **Live Data Stream**: A simulated live data feed that appends a new realistic data point every 5 seconds, triggering alerts if sudden large price swings are predicted.

### 3.3 Dashboard and Navigation
- **Persistent Sidebar**: Houses filters for Commodity, Market Region, Outlier Clipping, Test Size, and Model Comparison selection.
- **Admin Page Navigation**: Uses radio buttons persisted in session state for ghost-free navigation between different dashboard views:
  - **Overview**: High-level metrics for the best-performing model.
  - **Comparison**: Tabular and bar chart comparisons of all trained models (RMSE, MAE, R², Accuracy).
  - **Charts**: Interactive Plotly visualizations including Actual vs Predicted line charts and Parity scatter plots.
  - **Forecast & Advice**: Actionable predictions for the next period, percentage change, and explicit buy/sell recommendations.
  - **Data**: A tabular preview of the active dataset.

### 3.4 Machine Learning Pipeline
- **Preprocessing**: Handles outlier clipping (IQR method), generates lag features (Price_Lag1, Price_Lag7, Price_Rolling7), and applies one-hot encoding for market regions.
- **Model Training**: Trains and evaluates three distinct models: Support Vector Regressor (SVR), Random Forest, and XGBoost.
- **Best Model Selection**: Automatically identifies and selects the best model based on the lowest Root Mean Squared Error (RMSE).

## 4. UI/UX Guidelines
- **Theme**: Dark mode aesthetic with vibrant, harmonious colors (e.g., emerald green `#10b981` for success/growth, red `#ef4444` for drops/alerts).
- **Responsiveness**: Utilizes Streamlit's `wide` layout. Elements are structured using column layouts for clean, dashboard-style presentation.
- **No-Ghosting**: Relies on session-state-driven radio navigation instead of native tabs to prevent rendering artifacts or "ghosting".

## 5. Non-Functional Requirements
- **Performance**: The model training pipeline must execute efficiently. Datasets are capped/trimmed (e.g., last 1500 rows) for live streaming to maintain UI responsiveness.
- **Reliability**: Graceful error handling for CSV uploads (schema validation) and empty data states.
