import pandas as pd

# --- LOAD DATA AGAIN (IMPORTANT) ---
cycle_df = pd.read_csv("project_data/raw/menstrual.csv", encoding='latin1')
pcos_df = pd.read_csv("project_data/raw/pcos.csv", encoding='latin1')
thyroid_df = pd.read_csv("project_data/raw/thyroid.csv", encoding='latin1')
stress_df = pd.read_csv("project_data/raw/stress.csv", encoding='latin1')
synthetic_df = pd.read_excel("project_data/raw/women_health_synthetic.xlsx")

# --- STANDARDIZE COLUMN NAMES ---
cycle_df.columns = cycle_df.columns.str.lower().str.strip()
pcos_df.columns = pcos_df.columns.str.lower().str.strip()
thyroid_df.columns = thyroid_df.columns.str.lower().str.strip()
stress_df.columns = stress_df.columns.str.lower().str.strip()
synthetic_df.columns = synthetic_df.columns.str.lower().str.strip()

# -------------------------------
# STEP 2: CLEANING + NORMALIZATION
# -------------------------------

# --- CLEAN PCOS DATA ---
pcos_df = pcos_df.drop(columns=["sl._no", "patient_file_no."], errors='ignore')

pcos_df = pcos_df.rename(columns={
    "pcos_y_n": "pcos",
    "age_yrs": "age",
    "weight_kg": "weight",
    "heightcm": "height",
    "bmi": "bmi",
    "cycle_lengthdays": "cycle_length"
})

# --- NORMALIZE STRESS SCORE ---
stress_df["stress_score"] = stress_df["stress_score"] / 10

# --- FINAL CHECK ---
print("PCOS Cleaned:\n", pcos_df.head(), "\n")
print("Stress Normalized:\n", stress_df.head(), "\n")