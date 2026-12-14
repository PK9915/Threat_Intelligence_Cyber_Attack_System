import pandas as pd
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

FEATURES_DIR = PROJECT_DIR / "data" / "features"
OUTPUT_DIR = PROJECT_DIR / "data" / "model_ready"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "model_dataset.csv"


# ============================================================
# SETTINGS
# ============================================================

CHUNK_SIZE = 100000

# Maximum number of rows to keep for each attack class
# This prevents very large classes from dominating the dataset.
MAX_ROWS_PER_CLASS = 20000


# ============================================================
# FIND FEATURE FILES
# ============================================================

files = list(FEATURES_DIR.glob("*.csv"))

print("=" * 70)
print("MODEL DATA PREPARATION")
print("=" * 70)

print(f"\nFeature files found: {len(files)}")

if len(files) == 0:
    print("\nERROR: No CSV files found in data/features/")
    print("Please run feature_engineering.py first.")
    exit()


# ============================================================
# PROCESS FILES
# ============================================================

all_data = []

for file in files:

    print("\n" + "-" * 70)
    print("Processing:", file.name)
    print("-" * 70)

    file_parts = []

    try:

        for chunk in pd.read_csv(
            file,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):

            # ------------------------------------------------
            # Clean column names
            # ------------------------------------------------

            chunk.columns = (
                chunk.columns
                .str.strip()
            )

            # ------------------------------------------------
            # Check Label column
            # ------------------------------------------------

            if "Label" not in chunk.columns:

                print("WARNING: Label column not found.")
                continue

            # ------------------------------------------------
            # Clean labels
            # ------------------------------------------------

            chunk["Label"] = (
                chunk["Label"]
                .astype(str)
                .str.strip()
            )

            # Remove invalid labels
            chunk = chunk[
                chunk["Label"].notna()
            ]

            chunk = chunk[
                chunk["Label"] != ""
            ]

            # ------------------------------------------------
            # Remove infinite values
            # ------------------------------------------------

            chunk = chunk.replace(
                [float("inf"), float("-inf")],
                pd.NA
            )

            # ------------------------------------------------
            # Add source file information
            # ------------------------------------------------

            chunk["Source_File"] = file.name

            file_parts.append(chunk)

        if file_parts:

            file_data = pd.concat(
                file_parts,
                ignore_index=True
            )

            print(
                "Rows loaded:",
                len(file_data)
            )

            # ------------------------------------------------
            # Limit rows per class
            # ------------------------------------------------

            balanced_parts = []

            for label, group in file_data.groupby(
                "Label",
                dropna=False
            ):

                if len(group) > MAX_ROWS_PER_CLASS:

                    group = group.sample(
                        n=MAX_ROWS_PER_CLASS,
                        random_state=42
                    )

                balanced_parts.append(group)

            file_data = pd.concat(
                balanced_parts,
                ignore_index=True
            )

            print(
                "Rows after class limiting:",
                len(file_data)
            )

            file_parts = None

            all_data.append(file_data)

    except Exception as e:

        print(
            f"ERROR processing {file.name}: {e}"
        )


# ============================================================
# COMBINE DATA
# ============================================================

if not all_data:

    print("\nERROR: No usable data was found.")
    exit()


print("\n" + "=" * 70)
print("COMBINING DATA")
print("=" * 70)

data = pd.concat(
    all_data,
    ignore_index=True
)

print("\nTotal rows:", len(data))
print("Total columns:", len(data.columns))


# ============================================================
# REMOVE DUPLICATE ROWS
# ============================================================

before_duplicates = len(data)

data = data.drop_duplicates()

duplicates_removed = (
    before_duplicates - len(data)
)

print(
    "\nDuplicate rows removed:",
    duplicates_removed
)


# ============================================================
# REMOVE COMPLETELY EMPTY COLUMNS
# ============================================================

empty_columns = [
    column
    for column in data.columns
    if data[column].isna().all()
]

if empty_columns:

    print(
        "\nEmpty columns removed:",
        empty_columns
    )

    data = data.drop(
        columns=empty_columns
    )


# ============================================================
# DISPLAY LABEL DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("LABEL DISTRIBUTION")
print("=" * 70)

label_counts = data["Label"].value_counts()

print(label_counts)


# ============================================================
# SAVE DATASET
# ============================================================

print("\n" + "=" * 70)
print("SAVING MODEL DATASET")
print("=" * 70)

data.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nModel-ready dataset saved to:\n{OUTPUT_FILE}"
)

print("\nFinal rows:", len(data))
print("Final columns:", len(data.columns))

print("\n" + "=" * 70)
print("MODEL DATA PREPARATION COMPLETED")
print("=" * 70)