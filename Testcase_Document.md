# Test Case Document: Agriculture Price Predictor

## 1. Unit Tests

### 1.1 Data Processor (`data_processor.py`)
| Test ID | Module | Scenario | Expected Result | Pass/Fail |
|---------|--------|----------|-----------------|-----------|
| DP-01 | Data Generation | Generate historical data for 'Potato' with 200 samples. | Returns a DataFrame with 200 rows and required columns (Date, Price, etc.). | |
| DP-02 | Data Simulation | Validate simulated price contains no negative values. | Minimum price is clamped to 100. | |
| DP-03 | Feature Engineering | Process data with `clip_outliers=True`. | Outliers above 1.5 IQR are clipped. X and y are returned correctly. | |
| DP-04 | Feature Engineering | Process data with < 10 rows. | Returns `None, None` to prevent training errors. | |
| DP-05 | Live Data Generation | Call `get_latest_data`. | Returns DataFrame with exactly 1 appended row simulating the next day. | |

### 1.2 Model Trainer (`model_trainer.py`)
| Test ID | Module | Scenario | Expected Result | Pass/Fail |
|---------|--------|----------|-----------------|-----------|
| MT-01 | Model Training | Pass valid X, y and `test_size=0.20`. | Returns metrics_df, trained models dict, predictions, and scaler. | |
| MT-02 | Metric Calculation | Evaluate `calculate_accuracy` with perfect predictions. | Returns 100.0%. | |
| MT-03 | Metric Calculation | Evaluate `calculate_accuracy` with all predictions off by >10%. | Returns 0.0%. | |
| MT-04 | Forecasting | Call `forecast_future` with steps=1. | Returns a forecast dictionary for all trained models with 1 prediction each. | |

### 1.3 Visualizer (`visualizer.py`)
| Test ID | Module | Scenario | Expected Result | Pass/Fail |
|---------|--------|----------|-----------------|-----------|
| VZ-01 | Chart Generation | Call `create_actual_vs_predicted_chart` with valid arrays. | Returns a valid Plotly Figure object. | |
| VZ-02 | Parity Plot | Call `create_parity_plot` with valid arrays. | Returns a valid Plotly Figure object. | |

## 2. Integration Tests
| Test ID | Scenario | Expected Result | Pass/Fail |
|---------|----------|-----------------|-----------|
| INT-01 | End-to-end Pipeline | Run `run_training_pipeline()` in `app.py`. | State variables (`trained`, `models`, `metrics`, `forecasts`) are successfully populated. |
| INT-02 | CSV Upload to Train | Upload valid CSV -> Check Pipeline. | Data is parsed, state updates, pipeline runs automatically without errors. |

## 3. User Acceptance Tests (UAT)

| Test ID | Role | Action | Expected Result | Pass/Fail |
|---------|------|--------|-----------------|-----------|
| UAT-01 | Any | Attempt login with invalid credentials. | System displays "Invalid credentials" error. | |
| UAT-02 | Customer | Login with customer credentials. | Redirected to Dashboard. Only "Forecast & Advice" is visible. Sidebar controls are hidden. | |
| UAT-03 | Admin | Login with admin credentials. | Full access granted. All navigation options and technical controls are visible. | |
| UAT-04 | Admin | Change Market Region filter in sidebar. | Application detects change, sets `needs_retrain`, and successfully retrains models for the new region. | |
| UAT-05 | Admin | Navigate between Overview, Comparison, and Charts. | UI updates immediately without Streamlit "ghosting" or layout breakage. | |
| UAT-06 | Admin | Observe the application for 10 seconds. | "Live rows appended" counter increments by 2 (updates every 5 seconds). | |
| UAT-07 | Admin | Upload a CSV missing the 'Price' column. | Upload rejected. Error message "Missing columns: Price" is displayed. | |
