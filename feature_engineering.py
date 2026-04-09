import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# --- LOAD FINAL DATASET ---
df = pd.read_csv("project_data/processed/final_dataset_with_scores.csv")

# -------------------------------
# SELECT FEATURES FOR CLUSTERING
# -------------------------------
features = df[[
    "cycle_irregularity",
    "hormonal_stability_index",
    "pcos_risk_score",
    "thyroid_risk_score",
    "stress_impact",
    "fibroid_risk_score"
]]

# -------------------------------
# NORMALIZE DATA (IMPORTANT)
# -------------------------------
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# -------------------------------
# APPLY K-MEANS CLUSTERING
# -------------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(scaled_features)

# -------------------------------
# MAP CLUSTERS TO MEANING
# -------------------------------
def label_cluster(c):
    if c == 0:
        return "Healthy"
    elif c == 1:
        return "Hormonal Imbalance"
    else:
        return "High Risk"

df["cluster_label"] = df["cluster"].apply(label_cluster)

# -------------------------------
# SAVE MODEL OUTPUT
# -------------------------------
df.to_csv("project_data/processed/final_clustered_dataset.csv", index=False)

# -------------------------------
# SAMPLE OUTPUT
# -------------------------------
sample = df.iloc[0]

print("\n===============================")
print(" FINAL PATIENT ANALYSIS")
print("===============================\n")

print(f"Hormonal Stability Index: {round(sample['hormonal_stability_index'],2)}")
print(f"Cycle Irregularity: {round(sample['cycle_irregularity'],2)}%")

print("\nRisk Assessment:")
print(f"PCOS Risk: {sample['pcos_risk']}")
print(f"Thyroid Risk: {sample['thyroid_risk']}")
print(f"Stress Impact: {sample['stress_level']}")
print(f"Fibroid Risk: {sample['fibroid_risk']}")

print("\nCluster Group:", sample["cluster_label"])
print("Life Stage:", sample["life_stage"])