import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

df = pd.read_parquet(r"D:\final_analysis_panel.parquet")
df = df[(df["fy"] >= 2015) & (df["fy"] <= 2025)].copy()

# Recalculate ROA and LEV cleanly from Assets
df["ROA_clean"] = np.where(df["Assets"] > 0, df["NetIncomeLoss"] / df["Assets"], np.nan)
df["LEV_clean"] = np.where((df["Assets"] > 0) & (df["Liabilities"] > 0) & (df["Liabilities"] < df["Assets"]),
                           df["Liabilities"] / df["Assets"], np.nan)

# 1% / 99% winsorize overall (on non-null values) for clean descriptives
def wins(s):
    if s.dropna().empty:
        return s
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    return s.clip(lo, hi)

for c in ["DA", "abs_DA", "ROA_clean", "LEV_clean", "SIZE"]:
    df[c] = wins(df[c])

print("=== CLEAN DESCRIPTIVE STATS ===")
desc = df[["DA", "abs_DA", "SIZE", "ROA_clean", "LEV_clean"]].describe().T[
    ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
]
print(desc.round(4))
desc.to_csv(r"D:\descriptive_stats_paper.csv")

# Regression with cleaned controls
df_reg = df.dropna(subset=["abs_DA", "SIZE", "ROA_clean", "LEV_clean"]).copy()
m = smf.ols(
    "abs_DA ~ SIZE + ROA_clean + LEV_clean + C(cik) + C(fy)",
    data=df_reg
).fit(cov_type="cluster", cov_kwds={"groups": df_reg["cik"]})

print("\n=== CLEAN REGRESSION ===")
print(m.summary2().tables[1].loc[["SIZE", "ROA_clean", "LEV_clean"]].round(4))
print(f"\nN = {int(m.nobs):,} | R2 = {m.rsquared:.4f} | Adj R2 = {m.rsquared_adj:.4f}")

# Save paper-ready table
pd.DataFrame({
    "Variable": ["SIZE", "ROA", "LEV"],
    "Coef": [m.params["SIZE"], m.params["ROA_clean"], m.params["LEV_clean"]],
    "Std.Err": [m.bse["SIZE"], m.bse["ROA_clean"], m.bse["LEV_clean"]],
    "p-value": [m.pvalues["SIZE"], m.pvalues["ROA_clean"], m.pvalues["LEV_clean"]],
}).to_csv(r"D:\regression_paper_table.csv", index=False)

print("\nSaved: D:\\descriptive_stats_paper.csv and D:\\regression_paper_table.csv")