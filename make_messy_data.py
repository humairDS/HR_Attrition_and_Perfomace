import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "raw" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
OUT = HERE / "data" / "raw" / "hr_attrition_messy.csv"
KEY = HERE / "data" / "raw" / "answer_key.json"

if not SRC.exists():
    raise SystemExit(f"Original file not found:\n  {SRC}\nPut the Kaggle CSV in that folder and run again.")

rng = np.random.default_rng(42)
df = pd.read_csv(SRC, encoding="utf-8-sig")
df.columns = df.columns.str.strip()
n = len(df)
key = {"original_rows": n}

# 1. Missing values
for col, frac in {"MonthlyIncome": 0.03, "JobSatisfaction": 0.04, "Age": 0.02}.items():
    idx = rng.choice(n, size=int(n * frac), replace=False)
    df[col] = df[col].astype(float)
    df.loc[idx, col] = np.nan
    key[f"missing_{col}"] = int(len(idx))

# 2. Inconsistent text labels
dept_variants = {
    "Sales": ["sales", "SALES ", " Sales"],
    "Research & Development": ["R&D", "research & development", "Research & Development "],
    "Human Resources": ["HR", "human resources"],
}
idx = rng.choice(n, size=90, replace=False)
for i in idx:
    df.at[i, "Department"] = str(rng.choice(dept_variants[df.at[i, "Department"]]))
key["department_variants_rows"] = 90

att_variants = {"Yes": ["yes", "Y"], "No": ["no", "N"]}
idx = rng.choice(n, size=40, replace=False)
for i in idx:
    df.at[i, "Attrition"] = str(rng.choice(att_variants[df.at[i, "Attrition"]]))
key["attrition_variants_rows"] = 40

# 3. Impossible values
age_ok = df.index[df["Age"].notna()].to_numpy()
idx = rng.choice(age_ok, size=3, replace=False)
df.loc[idx, "Age"] = [150, 5, 999]
key["impossible_age_rows"] = 3

idx = rng.choice(n, size=3, replace=False)
df.loc[idx, "TotalWorkingYears"] = -1
key["negative_total_working_years_rows"] = 3

# 4. Extreme income outliers (data-entry errors, x10)
inc_ok = df.index[df["MonthlyIncome"].notna()].to_numpy()
idx = rng.choice(inc_ok, size=5, replace=False)
df.loc[idx, "MonthlyIncome"] = df.loc[idx, "MonthlyIncome"] * 10
key["income_x10_rows"] = 5

# 5. Wrong data type: some incomes stored as text like "$5,993"
inc_ok = df.index[df["MonthlyIncome"].notna()].to_numpy()
idx = rng.choice(inc_ok, size=40, replace=False)
df["MonthlyIncome"] = df["MonthlyIncome"].astype(object)
for i in idx:
    df.at[i, "MonthlyIncome"] = f"${int(df.at[i, 'MonthlyIncome']):,}"
df["MonthlyIncome"] = df["MonthlyIncome"].apply(
    lambda v: v if isinstance(v, str) or pd.isna(v) else int(v)
)
key["income_text_format_rows"] = 40

# 6. Duplicate rows (appended at the end)
dups = df.sample(n=25, random_state=42)
df = pd.concat([df, dups], ignore_index=True)
key["duplicate_rows_added"] = 25
key["final_rows"] = int(len(df))

df.to_csv(OUT, index=False)
KEY.write_text(json.dumps(key, indent=2))
print(f"Saved messy dataset: {OUT}")
print(f"Rows: {len(df)} (original {n})")
print("Answer key saved. Do not open it until your cleaning is done.")