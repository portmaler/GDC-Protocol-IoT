import pandas as pd
import os

print("🔄 Extracting ALL real target packets for exact C validation...")

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
data_path = os.path.join(project_root, 'data', 'master_metadata_features_48k.csv')
out_dir = os.path.join(project_root, 'edge_benchmark')
out_path = os.path.join(out_dir, 'test_stream.csv')

features = ['period_ms', 'packet_length_bytes', 'queue_size_packets', 'max_retries', 'retry_delay_ms', 'distance_m', 'avg_rssi', 'avg_lqi']
target = 'pdr'

df = pd.read_csv(data_path)
df_target = df[df['TxP_level'] <= 7].dropna(subset=features + [target]).sample(frac=1.0, random_state=42)

# Grab ALL packets after the 200 calibration probes (Exact match to Table III)
test_stream = df_target.iloc[200:]
export_df = test_stream[features + [target]]

os.makedirs(out_dir, exist_ok=True)
export_df.to_csv(out_path, index=False, header=False)

print(f"✅ Exported {len(export_df)} packets securely to {out_path}")