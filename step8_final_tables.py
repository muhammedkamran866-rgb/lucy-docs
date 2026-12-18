import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

df = pd.read_parquet(r"D:\panel_da.parquet")
df = df[(df["fy"] >= 2015) & (df["fy"] <= 2025)].copy()
df["cik"] = df["cik"].astype(str).str.zfill(10)

# Clean impossible ratios before winsorizing
df.loc[df["Assets"] <= 0, ["ROA", "LEV", "SIZE"]] = np.nan

def wins_by_year(s):
    def _w(x):
        if x.dropna().empty:
            return x
        lo, hi = x.quantile(0.01), x.quantile(0.99)
        return x.clip(lo, hi)
    return s.groupby(df["fy"]).transform(_w)

for col in ["DA", "abs_DA", "ROA", "LEV"]:
    df[col] = wins_by_year(df[col])

# Descriptive stats
desc = df[["DA", "abs_DA", "SIZE", "ROA", "LEV"]].describe().T[
    ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
]
desc.to_csv(r"D:\descriptive_stats_final.csv")
print("=== FINAL DESCRIPTIVE STATS ===")
print(desc.round(4))

# Main regression
df_reg = df.dropna(subset=["abs_DA", "SIZE", "ROA", "LEV"]).copy()
m = smf.ols(
    "abs_DA ~ SIZE + ROA + LEV + C(cik) + C(fy)",
    data=df_reg
).fit(cov_type="cluster", cov_kwds={"groups": df_reg["cik"]})

print("\n=== REGRESSION MAIN VARIABLES ===")
print(m.summary2().tables[1].loc[["SIZE", "ROA", "LEV"]].round(4))
print(f"\nN = {int(m.nobs):,} | R2 = {m.rsquared:.4f} | Adj R2 = {m.rsquared_adj:.4f}")

# Save cleaned panel
df.to_parquet(r"D:\final_analysis_panel.parquet", index=False)
print("\nSaved: D:\\final_analysis_panel.parquet")