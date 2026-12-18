import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DA_IN = r"D:\panel_da.parquet"
CLEAN_OUT = r"D:\final_analysis_panel.parquet"
DESC_OUT = r"D:\descriptive_stats.csv"

# ---------------------------------------------------------
# 1. Load panel and filter to 2015-2025
# ---------------------------------------------------------
df = pd.read_parquet(DA_IN)
df = df[(df["fy"] >= 2015) & (df["fy"] <= 2025)].copy()
df["cik"] = df["cik"].astype(str).str.zfill(10)

print("Filtered 2015-2025 shape:", df.shape)
print("Unique firms:", df["cik"].nunique())

# ---------------------------------------------------------
# 2. Winsorize continuous variables at 1% / 99% by year
# ---------------------------------------------------------
def winsorize_by_year(series):
    def _wins(s):
        if s.dropna().empty:
            return s
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        return s.clip(lo, hi)
    return series.groupby(df["fy"]).transform(_wins)

for col in ["DA", "abs_DA", "ROA", "LEV"]:
    if col in df.columns:
        df[col] = winsorize_by_year(df[col])

# ---------------------------------------------------------
# 3. Descriptive statistics
# ---------------------------------------------------------
vars_desc = [c for c in ["DA", "abs_DA", "SIZE", "ROA", "LEV"] if c in df.columns]

print("\n=== Overall Descriptive Stats ===")
desc_overall = df[vars_desc].describe().T
print(desc_overall)

print("\n=== Mean by Year ===")
desc_year = df.groupby("fy")[vars_desc].mean()
print(desc_year)

desc_overall.to_csv(DESC_OUT)
print(f"\nSaved descriptive stats: {DESC_OUT}")

# ---------------------------------------------------------
# 4. Main regression: |DA| on controls + firm FE + year FE
# ---------------------------------------------------------
df_reg = df.dropna(subset=["abs_DA", "SIZE", "ROA", "LEV", "cik", "fy"]).copy()
print("\nRegression sample rows:", len(df_reg))
print("Regression unique firms:", df_reg["cik"].nunique())

if len(df_reg) > 0:
    model = smf.ols(
        "abs_DA ~ SIZE + ROA + LEV + C(cik) + C(fy)",
        data=df_reg
    ).fit(cov_type="cluster", cov_kwds={"groups": df_reg["cik"]})

    print("\n=== Main Regression: abs_DA ~ SIZE + ROA + LEV + Firm FE + Year FE ===")
    print(model.summary())

    with open(r"D:\regression_summary.txt", "w", encoding="utf-8") as f:
        f.write(model.summary().as_text())
    print("\nSaved regression summary: D:\\regression_summary.txt")

# ---------------------------------------------------------
# 5. Save cleaned analysis panel
# ---------------------------------------------------------
df.to_parquet(CLEAN_OUT, index=False)
print(f"Saved cleaned analysis panel: {CLEAN_OUT} | shape={df.shape}")