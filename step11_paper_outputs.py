import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf

df = pd.read_parquet(r"D:\final_panel_FINAL.parquet")
df = df[(df["fy"] >= 2015) & (df["fy"] <= 2025)].copy()
df["cik"] = df["cik"].astype(str).str.zfill(10)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150

# =========================================================
# TABLE 1 — Descriptive statistics
# =========================================================
vars_ = ["DA", "abs_DA", "SIZE", "ROA", "LEV"]
desc = df[vars_].describe().T[["count","mean","std","min","25%","50%","75%","max"]]
desc.columns = ["N","Mean","Std","Min","P25","Median","P75","Max"]
desc.index = ["DA","|DA|","Size","ROA","LEV"]
desc.round(4).to_csv(r"D:\Table1_Descriptive.csv")
print("Saved Table1_Descriptive.csv")
print(desc.round(4))

# =========================================================
# TABLE 2 — Main regression (firm + year FE, cluster by firm)
# =========================================================
reg = df.dropna(subset=["abs_DA","SIZE","ROA","LEV"]).copy()
m = smf.ols("abs_DA ~ SIZE + ROA + LEV + C(cik) + C(fy)", data=reg)\
      .fit(cov_type="cluster", cov_kwds={"groups": reg["cik"]})

tbl2 = pd.DataFrame({
    "Variable": ["Size (ln Assets)", "ROA", "Leverage"],
    "Coef":   [m.params["SIZE"], m.params["ROA"], m.params["LEV"]],
    "Std.Err":[m.bse["SIZE"],    m.bse["ROA"],    m.bse["LEV"]],
    "z":      [m.tvalues["SIZE"],m.tvalues["ROA"],m.tvalues["LEV"]],
    "p":      [m.pvalues["SIZE"],m.pvalues["ROA"],m.pvalues["LEV"]],
    "CI_low": [m.conf_int().loc["SIZE",0], m.conf_int().loc["ROA",0], m.conf_int().loc["LEV",0]],
    "CI_hi":  [m.conf_int().loc["SIZE",1], m.conf_int().loc["ROA",1], m.conf_int().loc["LEV",1]],
})
tbl2.round(4).to_csv(r"D:\Table2_MainRegression.csv", index=False)
print("\nSaved Table2_MainRegression.csv")
print(tbl2.round(4))
print(f"N={int(m.nobs):,}  R2={m.rsquared:.4f}  AdjR2={m.rsquared_adj:.4f}")

# =========================================================
# FIGURE 1 — Distribution of DA and |DA|
# =========================================================
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
sns.histplot(df["DA"].dropna().clip(-1, 1), bins=60, ax=ax[0], color="steelblue")
ax[0].set_title("Distribution of Signed DA"); ax[0].set_xlabel("DA")
sns.histplot(df["abs_DA"].dropna().clip(0, 1), bins=60, ax=ax[1], color="indianred")
ax[1].set_title("Distribution of |DA|"); ax[1].set_xlabel("|DA|")
plt.tight_layout()
plt.savefig(r"D:\Figure1_DA_Distribution.png", dpi=200)
plt.close()
print("Saved Figure1_DA_Distribution.png")

# =========================================================
# FIGURE 2 — Mean |DA| by fiscal year
# =========================================================
by_year = df.groupby("fy")["abs_DA"].mean()
fig, ax = plt.subplots(figsize=(8, 4))
by_year.plot(kind="line", marker="o", ax=ax, color="steelblue")
ax.set_title("Mean |DA| by Fiscal Year")
ax.set_xlabel("Fiscal Year"); ax.set_ylabel("Mean |DA|")
plt.tight_layout()
plt.savefig(r"D:\Figure2_AbsDA_by_Year.png", dpi=200)
plt.close()
print("Saved Figure2_AbsDA_by_Year.png")

# =========================================================
# FIGURE 3 — Descriptive means by year
# =========================================================
yrs = df.groupby("fy")[["DA","abs_DA","SIZE","ROA","LEV"]].mean()
fig, ax = plt.subplots(figsize=(8, 5))
yrs[["abs_DA","ROA","LEV"]].plot(ax=ax, marker="o")
ax.set_title("Mean Firm Characteristics by Year")
ax.set_xlabel("Fiscal Year")
plt.tight_layout()
plt.savefig(r"D:\Figure3_Mean_By_Year.png", dpi=200)
plt.close()
print("Saved Figure3_Mean_By_Year.png")