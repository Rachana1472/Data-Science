import pandas as pd

# --- LOAD DATA ---
cycle_df = pd.read_csv("project_data/raw/menstrual.csv", encoding='latin1')
pcos_df = pd.read_csv("project_data/raw/pcos.csv", encoding='latin1')
thyroid_df = pd.read_csv("project_data/raw/thyroid.csv", encoding='latin1')
stress_df = pd.read_csv("project_data/raw/stress.csv", encoding='latin1')
synthetic_df = pd.read_excel("project_data/raw/women_health_synthetic.xlsx")

# --- STANDARDIZE COLUMN NAMES ---
for df in [cycle_df, pcos_df, thyroid_df, stress_df, synthetic_df]:
    df.columns = df.columns.str.lower().str.strip()

# --- CLEAN PCOS ---
pcos_df = pcos_df.drop(columns=["sl._no", "patient_file_no."], errors='ignore')
pcos_df = pcos_df.rename(columns={
    "pcos_y_n": "pcos",
    "age_yrs": "age",
    "weight_kg": "weight",
    "heightcm": "height",
    "bmi": "bmi",
    "cycle_lengthdays": "cycle_length"
})

# --- NORMALIZE STRESS ---
stress_df["stress_score"] = stress_df["stress_score"] / 10

# --- SELECT IMPORTANT FEATURES ONLY ---
cycle_df = cycle_df[["id", "age", "cycle_length", "cycle_variability"]]
pcos_df = pcos_df[["age", "bmi", "pcos"]]
thyroid_df = thyroid_df[["id", "tsh", "t3", "t4"]]
stress_df = stress_df[["id", "stress_score", "sleep_hours"]]
synthetic_df = synthetic_df[[
    "id", "age", "fatigue", "cramps", "pms_severity",
    "pcos_symptom_score", "thyroid_symptom_score",
    "fibroid_symptom_score", "hormonal_stability_index"
]]

# --- MERGE ALL DATASETS ---
master_df = cycle_df.merge(stress_df, on="id", how="inner")
master_df = master_df.merge(thyroid_df, on="id", how="inner")
master_df = master_df.merge(synthetic_df, on=["id", "age"], how="inner")
master_df = master_df.merge(pcos_df, on="age", how="inner")

# --- SAVE MASTER DATASET ---
master_df.to_csv("project_data/processed/master_dataset.csv", index=False)

# --- FINAL OUTPUT CHECK ---
print("MASTER DATASET CREATED ✅")
print(master_df.head())
print("\nShape:", master_df.shape)