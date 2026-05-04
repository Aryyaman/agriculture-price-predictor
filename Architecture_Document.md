# System Architecture Document: Agriculture Price Predictor

## 1. System Overview
The Agriculture Price Predictor is built as a monolithic, interactive Python web application. It utilizes a modular, multi-file structure separating the presentation logic from data processing, machine learning, and visualization components.

## 2. Technology Stack
- **Web Framework**: Streamlit (Python)
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-learn (SVR, Random Forest, Data Scaling), XGBoost
- **Visualization**: Plotly Graph Objects
- **Deployment**: Configured for Jenkins CI/CD Blue-Green Deployment using Docker and Nginx (as per environment history).

## 3. High-Level Architecture
The system is divided into four primary modules:

```mermaid
graph TD
    User([User]) --> App[Presentation Layer <br> app.py]
    App --> DP[Data Processing Layer <br> data_processor.py]
    App --> MT[Machine Learning Layer <br> model_trainer.py]
    App --> Viz[Visualization Layer <br> visualizer.py]
    
    DP --> MT
    MT --> Viz
    DP -.-> CSV[(CSV Data)]
    DP -.-> SimData((Simulated Data))
```

### 3.1 Presentation Layer (`app.py`)
- Acts as the main entry point and orchestrator.
- Manages the Streamlit UI components, layout, and styling.
- Handles user authentication and session state management.
- Controls page routing and live-stream update loops (`time.sleep(5)` with `st.rerun()`).

### 3.2 Data Processing Layer (`data_processor.py`)
- **Data Ingestion**: Functions for loading real data (`load_real_data`) and parsing CSVs.
- **Data Simulation**: `generate_historical_data` and `get_latest_data` simulate market behaviors using AR(1) momentum, seasonality (sine waves), and supply-demand relationships.
- **Preprocessing Pipeline**: `preprocess_data` handles outlier clipping (IQR), lag feature engineering (Lag1, Lag7, Rolling7), and one-hot encoding for categorical market data.

### 3.3 Machine Learning Layer (`model_trainer.py`)
- **Training Module**: `train_models` splits data, applies standard scaling, and trains SVR, Random Forest, and XGBoost concurrently.
- **Evaluation**: Calculates MAE, RMSE, MSE, R², and a custom Accuracy metric (predictions within a 10% threshold).
- **Forecasting**: `forecast_future` constructs future feature sets using the latest available data to output next-period predictions.

### 3.4 Visualization Layer (`visualizer.py`)
- Encapsulates all Plotly graph generation logic.
- Functions include `create_actual_vs_predicted_chart` (Time Series), `create_parity_plot` (Scatter), and `create_rmse_bar_chart` (Bar).
- Enforces a unified `plotly_dark` aesthetic across all charts.

## 4. Data Flow

```mermaid
sequenceDiagram
    participant User
    participant App as app.py
    participant Session as st.session_state
    participant DP as data_processor.py
    participant MT as model_trainer.py
    participant Viz as visualizer.py

    User->>App: Upload CSV / Select Data
    App->>Session: Store Raw Data
    App->>DP: Request Pre-processing
    DP->>Session: Fetch Raw Data
    DP-->>App: Return X, y
    App->>MT: Train Models (X, y)
    MT-->>App: Return Models, Metrics
    App->>Session: Store Models & Results
    App->>Viz: Generate Charts (Results)
    Viz-->>App: Return Plotly Figures
    App-->>User: Display Metrics & Charts
```

1. **Input**: Data is either simulated or ingested via CSV upload in `app.py`.
2. **State**: Raw data is stored in `st.session_state.data`.
3. **Pre-processing**: When filters change or training is forced, `data_processor.py` extracts features and target variables (X, y).
4. **Training**: `model_trainer.py` fits the models and computes metrics.
5. **Storage**: Trained models, predictions, test sets, and metrics are saved to `st.session_state`.
6. **Rendering**: `app.py` passes the results to `visualizer.py` to render interactive charts and displays numerical metrics to the user.

## 5. Deployment Architecture (Blue-Green)
*(Based on project configuration history)*

```mermaid
graph LR
    Dev([Developer]) -->|Push Code| Git[Git Repository]
    Git --> Jenkins[Jenkins CI/CD]
    Jenkins -->|Builds| Docker[Docker Image]
    Docker --> Blue[Blue Container <br> Active]
    Docker --> Green[Green Container <br> Idle/Staging]
    
    User([End User]) --> Nginx[Nginx Load Balancer]
    Nginx ==>|Routes Traffic| Blue
    Nginx -.->|Cutover| Green
```

- **Jenkins Pipeline**: Automates the build and deployment process.
- **Docker**: The application is containerized.
- **Nginx**: Acts as a reverse proxy/load balancer to switch traffic seamlessly between a "Blue" (active) container and a "Green" (new release) container, ensuring zero-downtime updates.
