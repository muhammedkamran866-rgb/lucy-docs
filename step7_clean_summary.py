import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

df = pd.read_parquet(r"D:\final_analysis_panel.parquet")
df = df.dropna(subset=["abs_DA", "SIZE", "ROA", "LEV", "cik", "fy"]).copy()

# Regression with firm + year FE, clustered by firm
model = smf.ols(
    "abs_DA ~ SIZE + ROA + LEV + C(cik) + C(fy)",
    data=df
).fit(cov_type="cluster", cov_kwds={"groups": df["cik"]})

# Print ONLY the main variables and overall fit
main_vars = ["SIZE", "ROA", "LEV"]
print("=== MAIN VARIABLES ===")
print(model.summary2().tables[1].loc[main_vars])

print("\n=== MODEL FIT ===")
print(f"N observations : {int(model.nobs):,}")
print(f"R-squared      : {model.rsquared:.4f}")
print(f"Adj. R-squared : {model.rsquared_adj:.4f}")
print(f"F-statistic    : {model.fvalue:.2f}")

# Also print the descriptive stats saved earlier
print("\n=== DESCRIPTIVE STATS ===")
print(pd.read_csv(r"D:\descriptive_stats.csv", index_col=0))