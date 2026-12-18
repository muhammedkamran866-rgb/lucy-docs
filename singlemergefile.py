import os

PROJECT_DIR = r"C:\newfolder\PythonProject5(managment lacy file)"
OUT_FILE = r"D:\all_project_for_ai.txt"

# Files to include (Python scripts + CSVs + TXT)
include_extensions = (".py", ".csv", ".txt")

skip_files = ["merge_for_ai.py"]  # don't include this merger itself

with open(OUT_FILE, "w", encoding="utf-8") as out:
    out.write("=== PROJECT FILES MERGED FOR AI REVIEW ===\n\n")

    # 1. Add parquet metadata summary instead of binary files
    out.write("=== PARQUET FILE SUMMARIES (binary files not included) ===\n")
    for fname in sorted(os.listdir(PROJECT_DIR)):
        if fname.endswith(".parquet"):
            fpath = os.path.join(PROJECT_DIR, fname)
            size_mb = os.path.getsize(fpath) / (1024 * 1024)
            out.write(f"- {fname}: {size_mb:.2f} MB\n")
    out.write("\n")

    # 2. Merge all .py, .csv, .txt files
    for fname in sorted(os.listdir(PROJECT_DIR)):
        if fname in skip_files:
            continue
        if fname.endswith(include_extensions):
            fpath = os.path.join(PROJECT_DIR, fname)
            if os.path.isfile(fpath):
                out.write("\n" + "=" * 80 + "\n")
                out.write(f"FILE: {fname}\n")
                out.write("=" * 80 + "\n")
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        out.write(f.read())
                except Exception as e:
                    out.write(f"[Error reading file: {e}]\n")
                out.write("\n")

print(f"Done! Merged file saved to: {OUT_FILE}")
print(f"Size: {os.path.getsize(OUT_FILE)/1024:.1f} KB")