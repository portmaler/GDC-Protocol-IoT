import os
import time
import pandas as pd
import numpy as np
import xgboost as xgb
import m2cgen as m2c
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("🔄 Booting Bare-Metal C-Code Exporter...")

# ==========================================
# 1. LOAD DATA (Source & Target Domains)
# ==========================================
features = ['period_ms', 'packet_length_bytes', 'queue_size_packets', 'max_retries', 'retry_delay_ms', 'distance_m', 'avg_rssi', 'avg_lqi']
target = 'pdr'
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(os.path.dirname(script_dir), 'data', 'master_metadata_features_48k.csv')

df = pd.read_csv(data_path)

# Source Data for Global XGBoost
df_source = df[df['TxP_level'] >= 11].dropna(subset=features + [target])
X_src_train, _, y_src_train, _ = train_test_split(df_source[features], df_source[target], test_size=0.1, random_state=42)

# Target Data for Adapters (200 samples)
df_target = df[df['TxP_level'] <= 7].dropna(subset=features + [target]).sample(frac=1.0, random_state=42)
calibration_packets = df_target.head(200)

X_calib = calibration_packets[features]
y_calib = calibration_packets[target].values

# ==========================================
# 2. TRAIN ALL MODELS (BUG FIXED)
# ==========================================
print("Training models...")

# 0. Global XGBoost Baseline
global_xgb = xgb.XGBRegressor(n_estimators=100, max_depth=6, n_jobs=-1, random_state=42, base_score=0.5)
global_xgb.fit(X_src_train, y_src_train)

# 1. GDC Random Forest Adapter (NOW TRAINED ON RESIDUALS)
base_preds_calib = global_xgb.predict(X_calib)
residuals = y_calib - base_preds_calib

rf_adapter = RandomForestRegressor(n_estimators=50, max_depth=5, min_samples_leaf=4, random_state=42, n_jobs=-1)
rf_adapter.fit(X_calib, residuals)

# 2. MLP Baseline 
mlp_baseline = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, activation='relu', random_state=42)
mlp_baseline.fit(X_calib, y_calib)

# 3. Linear Adapter
linear_adapter = LinearRegression()
linear_adapter.fit(X_calib, y_calib)

# ==========================================
# 3. EXPORT TO PURE C CODE
# ==========================================
print("\n--- EXPORTING TO BARE-METAL C ---")
output_dir = os.path.join(os.path.dirname(script_dir), "edge_benchmark", "generated_models")
os.makedirs(output_dir, exist_ok=True)

def export_tree_to_c(model, filename, function_name):
    c_code = m2c.export_to_c(model)
    c_code = c_code.replace("double score(", f"double {function_name}(")
    filepath = os.path.join(output_dir, f"{filename}.c")
    with open(filepath, "w") as f:
        f.write(c_code)

def export_mlp_to_c(mlp, filename, function_name):
    c_code = "#include <math.h>\n\n"
    c_code += f"double {function_name}(double *input) {{\n"
    
    # Layer 1
    w0, b0 = mlp.coefs_[0].T, mlp.intercepts_[0]
    c_code += f"    double h1[{len(b0)}];\n"
    for i in range(len(b0)):
        expr = f"{b0[i]}"
        for j in range(w0.shape[1]): expr += f" + ({w0[i][j]} * input[{j}])"
        c_code += f"    h1[{i}] = {expr};\n    if (h1[{i}] < 0.0) h1[{i}] = 0.0;\n"
        
    # Layer 2
    w1, b1 = mlp.coefs_[1].T, mlp.intercepts_[1]
    c_code += f"\n    double h2[{len(b1)}];\n"
    for i in range(len(b1)):
        expr = f"{b1[i]}"
        for j in range(w1.shape[1]): expr += f" + ({w1[i][j]} * h1[{j}])"
        c_code += f"    h2[{i}] = {expr};\n    if (h2[{i}] < 0.0) h2[{i}] = 0.0;\n"
        
    # Output Layer
    w2, b2 = mlp.coefs_[2].T, mlp.intercepts_[2]
    c_code += "\n    double out = " + f"{b2[0]}"
    for j in range(w2.shape[1]): c_code += f" + ({w2[0][j]} * h2[{j}])"
    c_code += ";\n    return out;\n}\n"
    
    filepath = os.path.join(output_dir, f"{filename}.c")
    with open(filepath, "w") as f: f.write(c_code)

export_tree_to_c(global_xgb, "xgb_baseline", "score_xgb")
export_tree_to_c(rf_adapter, "gdc_rf_adapter", "score_gdc")
export_tree_to_c(linear_adapter, "linear_adapter", "score_lin")
export_mlp_to_c(mlp_baseline, "mlp_baseline", "score_mlp")

print(f"\n🚀 Export Complete! Models updated correctly.")