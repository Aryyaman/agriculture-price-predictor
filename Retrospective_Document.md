# Project Retrospective: Agriculture Price Predictor

## 1. Project Overview
The Agriculture Price Predictor project aimed to create a robust, interactive dashboard to forecast agricultural commodity prices. The goal was to transition from basic linear trend models to realistic, machine-learning-driven forecasts considering supply, demand, seasonality, and market region. 

## 2. What Went Well
- **Advanced Machine Learning Pipeline**: We successfully transitioned from simple predictive models to a robust ensemble approach comparing Support Vector Regressors (SVR), Random Forests, and XGBoost. The inclusion of lag features (Lag1, Lag7, Rolling7) vastly improved the models' R² and accuracy metrics.
- **Dynamic Data Handling**: The application handles both dynamically simulated market data (incorporating AR(1) momentum and market shocks) and real historical data via CSV uploads seamlessly.
- **UI/UX Stabilization**: Earlier iterations suffered from Streamlit "ghosting" artifacts due to the use of native `st.tabs` and complex HTML injections. By migrating to a session-state-driven radio navigation system in the sidebar, we achieved a stable, "ghost-free", and highly performant dashboard.
- **Role-Based Access Control**: Implementing Admin and Customer roles provided clean separation of concerns, ensuring end-users are not overwhelmed by technical metrics.

## 3. Challenges Encountered
- **Streamlit Rendering Bugs**: Initially, blending raw HTML/CSS with Streamlit's native layout components caused visual glitches and overlapping elements upon state changes. This required a strict refactoring to rely more on native Streamlit columns and scoped CSS.
- **Live Stream State Management**: Implementing a 5-second auto-refresh for the live data stream without constantly triggering full model retraining required careful management of `st.session_state` flags (`needs_retrain`, `live_data_count`).
- **Data Sparsity in Market Filtering**: Filtering by specific market regions occasionally left too few data points for the ML models to train effectively. We had to implement safeguards to prevent crashes when row counts dropped below 10.

## 4. Lessons Learned
- **Session State is Key in Streamlit**: Relying heavily on `st.session_state` is critical for building complex, multi-page, or stateful applications in Streamlit to avoid redundant computations and UI glitches.
- **Feature Engineering Over Algorithm Selection**: While implementing XGBoost and SVR was beneficial, the most significant improvements in predictive accuracy came from creating lag and rolling average features (`Price_Lag1`, `Price_Rolling7`).

## 5. Action Items & Future Improvements
1. **Automated Testing Setup**: Implement `pytest` and automate the unit/integration tests outlined in the Testcase Document within the Jenkins pipeline.
2. **External API Integration**: Replace the simulated live data stream with a real-time agricultural commodities API (e.g., government data portals).
3. **Hyperparameter Tuning**: Introduce automated GridSearch or Optuna optimization for the models to dynamically adjust hyperparameters when new CSV data is uploaded.
4. **Enhanced Security**: Replace the hardcoded login credentials with a proper database-backed authentication system (e.g., Firebase, JWT, or OAuth).
