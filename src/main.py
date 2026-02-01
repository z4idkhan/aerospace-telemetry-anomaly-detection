import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import os

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "train_FD001.txt")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# --- 1. DATA LOADING ---
print(f"Loading NASA CMAPSS Data from {DATA_PATH}...")
cols = ["id","cycle","op1","op2","op3"] + [f"s{i}" for i in range(1,22)]
try:
    data = pd.read_csv(DATA_PATH, sep=" ", header=None)
    data = data.iloc[:, :len(cols)] # Drop extra parsed columns
    data.columns = cols
except FileNotFoundError:
    print("ERROR: train_FD001.txt not found in 'data' folder.")
    exit()

print(f"Data Loaded: {data.shape} | Engines: {data['id'].nunique()}")

# --- 2. FEATURE ENGINEERING (RUL CALCULATION) ---
# RUL = Remaining Useful Life (Max Cycle - Current Cycle)
rul = data.groupby("id")["cycle"].max()
data["RUL"] = data.apply(lambda x: rul[x["id"]] - x["cycle"], axis=1)

# --- 3. PREDICTIVE MODELING (Random Forest) ---
print("Training RUL Prediction Model...")
features = [f"s{i}" for i in range(1,22)] # Use all sensors
X = data[features]
y = data["RUL"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

regressor = RandomForestRegressor(n_estimators=100, random_state=42)
regressor.fit(X_train, y_train)

preds = regressor.predict(X_test)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print(f"Model Performance -> MAE: {mae:.2f} cycles | R² Score: {r2:.2f}")

# Plot 1: Prediction vs Actual
plt.figure(figsize=(10, 6))
plt.scatter(y_test, preds, alpha=0.5, color='blue', s=10)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel("Actual RUL (Cycles)")
plt.ylabel("Predicted RUL (Cycles)")
plt.title(f"Turbofan Engine RUL Prediction (MAE: {mae:.2f})")
plt.grid(True)
plt.savefig(os.path.join(PLOT_DIR, "rul_prediction.png"))
print("Saved RUL Plot.")

# --- 4. ANOMALY DETECTION (Isolation Forest) ---
# Analyzing Engine #1 specifically
print("Running Anomaly Detection on Engine 1...")
engine1 = data[data["id"] == 1].copy()
sensor = "s11" # Sensor 11 is often highly correlated with degradation

iso = IsolationForest(contamination=0.1, random_state=42)
engine1["anomaly"] = iso.fit_predict(engine1[[sensor]])

# Plot 2: Anomalies
plt.figure(figsize=(12, 6))
plt.plot(engine1["cycle"], engine1[sensor], label="Sensor Reading", color='green')
anomalies = engine1[engine1["anomaly"] == -1]
plt.scatter(anomalies["cycle"], anomalies[sensor], color='red', label="Anomaly Detected", s=50, zorder=5)
plt.xlabel("Flight Cycles")
plt.ylabel("Sensor 11 Value")
plt.title("Anomaly Detection: Early Warning System")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(PLOT_DIR, "anomaly_detection.png"))
print("Saved Anomaly Plot.")

print("Analysis Complete.")