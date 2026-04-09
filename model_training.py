import pandas as pd

# --- LOAD MASTER DATASET ---
df = pd.read_csv("project_data/processed/master_dataset.csv")

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------

# --- Cycle Irregularity (%) ---
df["cycle_irregularity"] = (df["cycle_variability"] / df["cycle_length"]) * 100

# --- Hormonal Stability Index (refined) ---
df["hormonal_stability_index"] = (
    100
    - (df["cycle_variability"] * 2)
    - (df["stress_score"] * 5)
    - (df["bmi"] * 0.5)
)

# --- PCOS Risk Score ---
df["pcos_risk_score"] = (
    df["bmi"] * 0.3 +
    df["pcos_symptom_score"] * 2 +
    df["cycle_variability"] * 1.5
)

# --- Thyroid Risk Score ---
df["thyroid_risk_score"] = (
    df["tsh"] * 2 +
    df["fatigue"] * 2 +
    df["thyroid_symptom_score"] * 1.5
)

# --- Stress Impact Score ---
df["stress_impact"] = (
    df["stress_score"] * 2 +
    (10 - df["sleep_hours"])
)

# --- Fibroid Risk Score ---
df["fibroid_risk_score"] = (
    df["fibroid_symptom_score"] * 2 +
    df["cycle_variability"] * 1.5 +
    df["cramps"] * 2
)

# -------------------------------
# CONVERT SCORES → LABELS
# -------------------------------

def get_risk_label(score):
    if score < 10:
        return "LOW"
    elif score < 20:
        return "MODERATE"
    else:
        return "HIGH"

df["pcos_risk"] = df["pcos_risk_score"].apply(get_risk_label)
df["thyroid_risk"] = df["thyroid_risk_score"].apply(get_risk_label)
df["fibroid_risk"] = df["fibroid_risk_score"].apply(get_risk_label)

# Stress label
df["stress_level"] = df["stress_impact"].apply(get_risk_label)

# -------------------------------
# LIFE STAGE CLASSIFICATION
# -------------------------------

def get_life_stage(age):
    if age < 25:
        return "Early Reproductive"
    elif age < 40:
        return "Reproductive"
    else:
        return "Late Reproductive"

df["life_stage"] = df["age"].apply(get_life_stage)

# -------------------------------
# SAVE UPDATED DATA
# -------------------------------

df.to_csv("project_data/processed/final_dataset_with_scores.csv", index=False)

# -------------------------------
# SAMPLE OUTPUT (ONE PATIENT)
# -------------------------------

sample = df.iloc[0]

print("\n===============================")
print("   Patient Health Analysis")
print("===============================\n")

print(f"Hormonal Stability Index: {round(sample['hormonal_stability_index'],2)}")
print(f"Cycle Irregularity: {round(sample['cycle_irregularity'],2)}%")

print("\nRisk Assessment:")
print(f"PCOS Risk: {sample['pcos_risk']}")
print(f"Thyroid Risk: {sample['thyroid_risk']}")
print(f"Stress Impact: {sample['stress_level']}")
print(f"Fibroid Risk: {sample['fibroid_risk']}")

print("\nLife Stage:", sample["life_stage"])