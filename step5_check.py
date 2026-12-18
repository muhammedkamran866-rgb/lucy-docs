import os
import pandas as pd

files = [
    r"D:\panel_long.parquet",
    r"D:\panel_wide.parquet",
    r"D:\panel_da.parquet",
]

for path in files:
    print("\n" + "=" * 60)
    print("FILE:", path)
    if not os.path.exists(path):
        print("STATUS: MISSING")
        continue

    df = pd.read_parquet(path)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("Unique CIKs:", df["cik"].nunique() if "cik" in df.columns else "N/A")

    if "fy" in df.columns:
        years = sorted(df["fy"].dropna().unique())
        print("FY range:", years[0], "->", years[-1], f"({len(years)} unique years)")
        print("Firms per year:")
        print(df.groupby("fy")["cik"].nunique().to_string())
    elif "year" in df.columns:
        years = sorted(df["year"].dropna().unique())
        print("Year range:", years[0], "->", years[-1], f"({len(years)} unique years)")

    if "DA" in df.columns:
        print("Non-missing DA:", df["DA"].notna().sum())
        print("Unique firms with DA:", df.loc[df["DA"].notna(), "cik"].nunique())