import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

# Load the file that actually exists
df = pd.read_parquet(r"D:\final_analysis_panel.parquet")
df = df[(df["fy"] >= 2015) & (df["fy"] <= 2025)].copy()
df["cik"] = df["cik"].astype(str).str.zfill(10)

# Clean out micro-cap / corrupt ratios before winsorizing
df.loc[(df["Assets"] < 1e5) | (df["Assets"] <= 0), ["ROA", "LEV", "SIZE"]] = np.nan
df["ROA"] = df["ROA"].where(df["ROA"].abs() < 5)

def win(s, lo=0.01, hi=0.99):
    x = s.dropna()
    if x.empty:
        return s
    ql, qh = x.quantile(lo), x.quantile(hi)
    return s.clip(ql, qh)

for c in ["DA", "abs_DA", "SIZE", "ROA", "LEV"]:
    df[c] = win(df[c])

print("=== FINAL DESCRIPTIVES ===")
desc = df[["DA", "abs_DA", "SIZE", "ROA", "LEV"]].describe().T[
    ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
]
print(desc.round(4))
desc.to_csv(r"D:\descriptive_stats_FINAL.csv")

reg = df.dropna(subset=["abs_DA", "SIZE", "ROA", "LEV"]).copy()
m = smf.ols(
    "abs_DA ~ SIZE + ROA + LEV + C(cik) + C(fy)",
    data=reg
).fit(cov_type="cluster", cov_kwds={"groups": reg["cik"]})

print("\n=== FINAL REGRESSION ===")
print(m.summary2().tables[1].loc[["SIZE", "ROA", "LEV"]].round(4))
print(f"N = {int(m.nobs):,} | R2 = {m.rsquared:.4f} | Adj R2 = {m.rsquared_adj:.4f}")

pd.DataFrame({
    "Variable": ["SIZE", "ROA", "LEV"],
    "Coef":     [m.params["SIZE"], m.params["ROA"], m.params["LEV"]],
    "Std.Err":  [m.bse["SIZE"],    m.bse["ROA"],    m.bse["LEV"]],
    "p-value":  [m.pvalues["SIZE"], m.pvalues["ROA"], m.pvalues["LEV"]],
}).to_csv(r"D:\regression_FINAL.csv", index=False)

df.to_parquet(r"D:\final_panel_FINAL.parquet", index=False)
print("\nSaved: descriptive_stats_FINAL.csv, regression_FINAL.csv, final_panel_FINAL.parquet")