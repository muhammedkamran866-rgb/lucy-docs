import os, json, glob
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = r"D:\companyfacts"
OUT = r"D:\panel_long.parquet"   # saved to D: to avoid filling C: drive

files = glob.glob(os.path.join(BASE, "*.json"))
print(f"Processing {len(files)} files...")

# Explicit schema prevents type mismatch errors (like cik as str vs int)
schema = pa.schema([
    ("cik", pa.string()),
    ("name", pa.string()),
    ("concept", pa.string()),
    ("end", pa.string()),
    ("val", pa.float64()),
    ("fy", pa.int32()),
    ("filed", pa.string()),
    ("accn", pa.string()),
])

writer = None
rows = []
skipped = 0
total_rows = 0

for i, path in enumerate(files):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        skipped += 1
        continue

    cik = str(data.get("cik")) if data.get("cik") is not None else None
    name = str(data.get("entityName")) if data.get("entityName") is not None else None
    usgaap = data.get("facts", {}).get("us-gaap", {})

    for concept, obj in usgaap.items():
        units = obj.get("units", {})
        for unit, facts in units.items():
            if unit != "USD":
                continue
            for rec in facts:
                if rec.get("form") != "10-K" or rec.get("fp") != "FY":
                    continue
                rows.append((
                    cik,
                    name,
                    str(concept),
                    str(rec.get("end")) if rec.get("end") is not None else None,
                    float(rec.get("val")) if rec.get("val") is not None else None,
                    int(rec.get("fy")) if rec.get("fy") is not None else None,
                    str(rec.get("filed")) if rec.get("filed") is not None else None,
                    str(rec.get("accn")) if rec.get("accn") is not None else None,
                ))

    # Flush every 2000 files so RAM stays low and C:/D: is safe
    if (i + 1) % 2000 == 0 or (i + 1) == len(files):
        df_chunk = pd.DataFrame(rows, columns=[f.name for f in schema])
        table = pa.Table.from_pandas(df_chunk, schema=schema, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(OUT, schema)
        writer.write_table(table)
        total_rows += len(df_chunk)
        rows = []
        print(f"Done {i+1}/{len(files)} | total rows saved: {total_rows}")

if writer is not None:
    writer.close()

print("Skipped files:", skipped)
print("Total rows:", total_rows)
print("Saved to:", OUT)