import os, io, time, random, zipfile
import requests
import numpy as np
import pandas as pd
import statsmodels.api as sm

WIDE_IN = r"D:\panel_wide.parquet"
PARTS_DIR = r"D:\sic_parts"
SIC_OUT = r"D:\sic_map.parquet"
DA_OUT = r"D:\panel_da.parquet"

os.makedirs(PARTS_DIR, exist_ok=True)
headers = {
    "User-Agent": "Academic Research kamran.research@gmail.com",
    "Accept-Encoding": "gzip, deflate",
}

# ---------------------------------------------------------
# 1. Download quarterly sub.txt with resume + pacing + retry
# ---------------------------------------------------------
for year in range(2015, 2026):
    for q in range(1, 5):
        part_file = os.path.join(PARTS_DIR, f"{year}q{q}.parquet")
        if os.path.exists(part_file):
            continue

        url = f"https://www.sec.gov/files/dera/data/financial-statement-data-sets/{year}q{q}.zip"
        success = False

        for attempt in range(4):
            try:
                time.sleep(0.5 + random.random() * 0.5)
                print(f"Downloading {year}q{q} (attempt {attempt+1}/4)...")
                r = requests.get(url, headers=headers, timeout=60)

                if r.status_code == 200:
                    z = zipfile.ZipFile(io.BytesIO(r.content))
                    if "sub.txt" in z.namelist():
                        with z.open("sub.txt") as f:
                            df = pd.read_csv(
                                f, sep="\t", dtype=str,
                                usecols=["cik", "sic"], on_bad_lines="skip"
                            )
                            df = df.drop_duplicates("cik")
                            df.to_parquet(part_file, index=False)
                            print(f"Saved {year}q{q} | rows={len(df)}")
                            success = True
                            break
                else:
                    print(f"HTTP {r.status_code} for {year}q{q}")
                    time.sleep(5)

            except Exception as e:
                wait = (2 ** attempt) + random.random()
                print(f"Retry {year}q{q} ({attempt+1}/4): {e} — sleeping {wait:.1f}s")
                time.sleep(wait)

        if not success:
            print(f"Skip {year}q{q} for now")

# Combine all downloaded parts
parts = [
    pd.read_parquet(os.path.join(PARTS_DIR, f))
    for f in os.listdir(PARTS_DIR)
    if f.endswith(".parquet")
]
sic_df = pd.concat(parts, ignore_index=True).drop_duplicates("cik")
sic_df.to_parquet(SIC_OUT, index=False)
print("Total unique SIC firms:", len(sic_df))

# ---------------------------------------------------------
# 2. Merge SIC & build Jones variables
# ---------------------------------------------------------
wide = pd.read_parquet(WIDE_IN)
print("Loaded wide panel:", wide.shape)

wide["cik"] = wide["cik"].astype(str).str.zfill(10)
sic_df["cik"] = sic_df["cik"].astype(str).str.zfill(10)
wide = wide.merge(sic_df, on="cik", how="left")
wide["sic2"] = wide["sic"].astype(str).str.extract(r"(\d{2})")[0]

rev_cols = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
]
wide["REV"] = np.nan
for c in rev_cols:
    if c in wide.columns:
        wide["REV"] = wide["REV"].combine_first(wide[c])

wide = wide.sort_values(["cik", "fy"]).reset_index(drop=True)
wide["TACC"] = wide["NetIncomeLoss"] - wide["NetCashProvidedByUsedInOperatingActivities"]

wide["Assets_lag"] = wide.groupby("cik")["Assets"].shift(1)
wide["REV_lag"] = wide.groupby("cik")["REV"].shift(1)
wide["REC_lag"] = wide.groupby("cik")["AccountsReceivableNetCurrent"].shift(1)

wide["delta_REV"] = wide["REV"] - wide["REV_lag"]
wide["delta_REC"] = wide["AccountsReceivableNetCurrent"] - wide["REC_lag"]
wide["Assets_lag"] = wide["Assets_lag"].where(wide["Assets_lag"] > 0)

wide["TACC_A"] = wide["TACC"] / wide["Assets_lag"]
wide["inv_A"] = 1.0 / wide["Assets_lag"]
wide["dREV_dREC_A"] = (wide["delta_REV"] - wide["delta_REC"]) / wide["Assets_lag"]
wide["PPE_A"] = wide["PropertyPlantAndEquipmentNet"] / wide["Assets_lag"]

def jones_resid(g):
    cols = ["TACC_A", "inv_A", "dREV_dREC_A", "PPE_A"]
    g = g.dropna(subset=cols)
    g = g[g["TACC_A"].abs() < 5]
    if len(g) < 15:
        return pd.Series(np.nan, index=g.index)
    X = sm.add_constant(g[["inv_A", "dREV_dREC_A", "PPE_A"]])
    model = sm.OLS(g["TACC_A"], X).fit()
    return pd.Series(model.resid, index=g.index)

print("Running modified Jones regressions...")
mask = wide["sic2"].notna() & wide["fy"].notna()
wide_sub = wide.loc[mask].copy()

resids = []
for (sic2, fy), grp in wide_sub.groupby(["sic2", "fy"]):
    r = jones_resid(grp)
    if len(r) > 0:
        resids.append(r)

if resids:
    da_series = pd.concat(resids)
    wide.loc[da_series.index, "DA"] = da_series
else:
    wide["DA"] = np.nan

wide["abs_DA"] = wide["DA"].abs()

wide["SIZE"] = np.log(wide["Assets"].where(wide["Assets"] > 0))
wide["ROA"] = wide["NetIncomeLoss"] / wide["Assets"].where(wide["Assets"] > 0)
wide["LOSS"] = np.where(wide["NetIncomeLoss"].notna(), (wide["NetIncomeLoss"] < 0).astype(int), np.nan)
if "Liabilities" in wide.columns:
    wide["LEV"] = wide["Liabilities"] / wide["Assets"].where(wide["Assets"] > 0)

print("Non-missing DA count:", wide["DA"].notna().sum())
print("Non-missing abs_DA count:", wide["abs_DA"].notna().sum())
print("Unique firms with DA:", wide.loc[wide["DA"].notna(), "cik"].nunique())

wide.to_parquet(DA_OUT, index=False)
print("Saved:", DA_OUT)
print(wide[["cik", "fy", "sic2", "DA", "abs_DA", "SIZE", "ROA", "LEV"]].dropna().head())