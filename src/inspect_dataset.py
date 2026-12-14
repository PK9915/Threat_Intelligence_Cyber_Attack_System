import pandas as pd
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

print("=" * 60)
print("CIC-IDS2017 DATASET INSPECTION")
print("=" * 60)

# Find CSV files
csv_files = list(DATA_DIR.glob("*.csv"))

print(f"\nCSV files found: {len(csv_files)}")

if not csv_files:
    print("No CSV files found in data/raw")
    exit()

for file in csv_files:
    print("\n" + "-" * 60)
    print("File:", file.name)

    try:
        # Read only first 5 rows for initial inspection
        df = pd.read_csv(file, nrows=5, encoding="latin1")

        print("Columns:", len(df.columns))
        print("Rows inspected:", len(df))

        print("\nColumn names:")
        for column in df.columns:
            print(" -", column)

        print("\nFirst 5 rows:")
        print(df.head())

    except Exception as e:
        print("Error reading file:", e)

print("\n" + "=" * 60)
print("INSPECTION COMPLETED")
print("=" * 60)