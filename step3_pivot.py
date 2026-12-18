import pandas as pd

IN = r"D:\panel_long.parquet"
OUT = r"D:\panel_wide.parquet"

# Only these us-gaap concepts are needed for the Jones model + controls
needed = {
    "Assets",
    "NetIncomeLoss",
    "NetCashProvidedByUsedInOperatingActivities",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "Revenues",
    "AccountsReceivableNetCurrent",
    "PropertyPlantAndEquipmentNet",
    "PropertyPlantAndEquipmentGross",
    "Liabilities",
    "StockholdersEquity",
    "OperatingIncomeLoss",
    "LongTermDebtNoncurrent",
    "LongTermDebtCurrent",
    "DebtCurrent",
    "CashAndCashEquivalentsAtCarryingValue",
}

print("Reading parquet and filtering concepts...")
df = pd.read_parquet(IN, columns=["cik", "concept", "end", "val", "fy", "filed"])
df = df[df["concept"].isin(needed)].copy()
print("Rows after concept filter:", len(df))

# Keep only fiscal years 2005-2025
df["fy"] = pd.to_numeric(df["fy"], errors="coerce")
df = df[(df["fy"] >= 2005) & (df["fy"] <= 2025)]
print("Rows after year filter:", len(df))

# Deduplicate restatements: keep latest 'filed' per (cik, concept, fy)
df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
df = df.sort_values("filed").drop_duplicates(
    subset=["cik", "concept", "fy"], keep="last"
)
print("Rows after dedup:", len(df))

# Pivot long -> wide (one row per cik-fy)
wide = df.pivot_table(
    index=["cik", "fy"],
    columns="concept",
    values="val",
    aggfunc="first"
).reset_index()

print("Wide shape:", wide.shape)
wide.to_parquet(OUT, index=False)
print("Saved:", OUT)
print(wide.head())