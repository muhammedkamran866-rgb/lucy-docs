import os, json, glob

BASE = r"D:\companyfacts"

files = glob.glob(os.path.join(BASE, "*.json"))
print("Number of JSON files:", len(files))
print("First 3 files:", files[:3])

if files:
    with open(files[0], "r", encoding="utf-8") as f:
        data = json.load(f)
    print("CIK:", data.get("cik"))
    print("Entity:", data.get("entityName"))
    print("Top keys:", list(data.keys()))
    print("Us-gaap concepts count:", len(data.get("facts", {}).get("us-gaap", {})))