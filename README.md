# AI-Driven Aerospace Engine Health Monitor

## Project Overview
A predictive maintenance system designed to estimate the **Remaining Useful Life (RUL)** of turbofan jet engines and detect anomalies in sensor data. This project utilizes the **NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation)** dataset to simulate real-world engine degradation scenarios.

## Objective
To demonstrate how Machine Learning can enhance aerospace mission safety by predicting component failure before it occurs, reducing downtime and preventing catastrophic failures.

## Methodology
1.  **Data Ingestion:** Processed high-dimensional sensor telemetry (21 sensors) from NASA's FD001 dataset.
2.  **RUL Estimation:** Implemented a **Random Forest Regressor** to predict how many flight cycles an engine has left based on current sensor readings.
3.  **Anomaly Detection:** Utilized **Isolation Forests** (Unsupervised Learning) to flag irregular sensor behaviors indicative of early-stage faults.

## Tech Stack
- **Python 3.x**
- **Scikit-Learn:** Random Forest & Isolation Forest algorithms.
- **Pandas/NumPy:** Data manipulation.
- **Matplotlib:** Visualization of degradation curves.

## Results
- **RUL Prediction Accuracy:** Achieved a Mean Absolute Error (MAE) of ~39 cycles.
- **Anomaly Detection:** Successfully isolated pre-failure spikes in Sensor 11 telemetry.
*(See `plots/` folder for visualization)*

## Relevance to Space Science
In missions like **Gaganyaan** or reusable launch vehicles (RLV), monitoring component health in real-time is critical. This project mimics the **IVHM (Integrated Vehicle Health Management)** systems used in modern avionics.