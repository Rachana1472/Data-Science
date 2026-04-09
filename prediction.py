import pandas as pd
import os

# --- LOAD FINAL CLUSTERED DATA ---
df = pd.read_csv("project_data/processed/final_clustered_dataset.csv")

# --- SELECT ONE PATIENT (example) ---
patient = df.iloc[0]

# -------------------------------
# PRINT FINAL OUTPUT
# -------------------------------

print("\n===============================")
print("   Patient Health Analysis")
print("===============================\n")

print(f"Hormonal Stability Index: {round(patient['hormonal_stability_index'],2)}")
print(f"Cycle Irregularity: {round(patient['cycle_irregularity'],2)}%")

print("\nRisk Assessment:")
print(f"PCOS Risk: {patient['pcos_risk']}")
print(f"Thyroid Risk: {patient['thyroid_risk']}")
print(f"Stress Impact: {patient['stress_level']}")
print(f"Fibroid Risk: {patient['fibroid_risk']}")

print("\nLife Stage:", patient["life_stage"])
print("Cluster Group:", patient["cluster_label"])

# -------------------------------
# IMAGE SELECTION LOGIC
# -------------------------------

image_path = ""

if patient["fibroid_risk"] == "HIGH":
    image_path = "project_data/images/uterus_reference_images/abnormal/"
else:
    image_path = "project_data/images/uterus_reference_images/normal/"

print("\nRecommended Reference Images from:")
print(image_path)

# (Optional: list images inside folder)
if os.path.exists(image_path):
    print("\nAvailable Images:")
    for img in os.listdir(image_path):
        print("-", img)