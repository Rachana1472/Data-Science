import pandas as pd

# Load datasets (with encoding fix)
cycle_df = pd.read_csv("project_data/raw/menstrual.csv", encoding='latin1')
pcos_df = pd.read_csv("project_data/raw/pcos.csv", encoding='latin1')
thyroid_df = pd.read_csv("project_data/raw/thyroid.csv", encoding='latin1')
stress_df = pd.read_csv("project_data/raw/stress.csv", encoding='latin1')

# Excel file → use read_excel
synthetic_df = pd.read_excel("project_data/raw/women_health_synthetic.xlsx")

# Standardize column names
cycle_df.columns = cycle_df.columns.str.lower().str.strip()
pcos_df.columns = pcos_df.columns.str.lower().str.strip()
thyroid_df.columns = thyroid_df.columns.str.lower().str.strip()
stress_df.columns = stress_df.columns.str.lower().str.strip()
synthetic_df.columns = synthetic_df.columns.str.lower().str.strip()

# Quick inspection
print("Cycle Data:\n", cycle_df.head(), "\n")
print("PCOS Data:\n", pcos_df.head(), "\n")
print("Thyroid Data:\n", thyroid_df.head(), "\n")
print("Stress Data:\n", stress_df.head(), "\n")
print("Synthetic Data:\n", synthetic_df.head(), "\n")

# Check missing values
print("Missing Values:\n")
print("Cycle:\n", cycle_df.isnull().sum(), "\n")
print("PCOS:\n", pcos_df.isnull().sum(), "\n")
print("Thyroid:\n", thyroid_df.isnull().sum(), "\n")
print("Stress:\n", stress_df.isnull().sum(), "\n")
print("Synthetic:\n", synthetic_df.isnull().sum(), "\n")