from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "03_Dataset"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

CHUNK_SIZE = 100_000

report_lines = []

report_lines.append("=" * 70)
report_lines.append("CIC-IDS2017 DATASET CLEANING REPORT")
report_lines.append("=" * 70)
report_lines.append("")


# ============================================================
# FIND CSV FILES
# ============================================================

csv_files = sorted(RAW_DIR.glob("*.csv"))

if not csv_files:
    print("ERROR: No CSV files found in data/raw")
    raise SystemExit

print("=" * 70)
print("CIC-IDS2017 DATASET CLEANING")
print("=" * 70)

print(f"\nCSV files found: {len(csv_files)}")

report_lines.append(f"CSV files found: {len(csv_files)}")
report_lines.append("")


# ============================================================
# PROCESS EACH FILE
# ============================================================

for file_number, input_file in enumerate(csv_files, start=1):

    print("\n" + "-" * 70)
    print(f"[{file_number}/{len(csv_files)}] Processing:")
    print(input_file.name)
    print("-" * 70)

    output_file = PROCESSED_DIR / input_file.name

    total_rows = 0
    missing_rows = 0
    invalid_rows = 0
    duplicate_rows = 0
    cleaned_rows = 0

    first_chunk = True

    # Used for detecting duplicate rows across chunks
    seen_hashes = set()

    try:

        for chunk_number, df in enumerate(
            pd.read_csv(
                input_file,
                chunksize=CHUNK_SIZE,
                low_memory=False
            ),
            start=1
        ):

            # ------------------------------------------------
            # ORIGINAL ROW COUNT
            # ------------------------------------------------

            total_rows += len(df)

            # ------------------------------------------------
            # CLEAN COLUMN NAMES
            # ------------------------------------------------

            df.columns = (
                df.columns
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
            )

            # ------------------------------------------------
            # FIND LABEL COLUMN
            # ------------------------------------------------

            label_column = None

            for column in df.columns:
                if column.strip().lower() == "label":
                    label_column = column
                    break

            if label_column is None:
                print("ERROR: Label column not found.")
                raise SystemExit

            # ------------------------------------------------
            # CLEAN LABEL VALUES
            # ------------------------------------------------

            df[label_column] = (
                df[label_column]
                .astype(str)
                .str.strip()
            )

            # ------------------------------------------------
            # CONVERT NUMERIC COLUMNS
            # ------------------------------------------------

            numeric_columns = [
                column
                for column in df.columns
                if column != label_column
            ]

            for column in numeric_columns:
                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

            # ------------------------------------------------
            # COUNT MISSING VALUES
            # ------------------------------------------------

            missing_mask = df.isnull().any(axis=1)

            missing_count = int(missing_mask.sum())

            missing_rows += missing_count

            # ------------------------------------------------
            # REPLACE INFINITE VALUES
            # ------------------------------------------------

            df.replace(
                [np.inf, -np.inf],
                np.nan,
                inplace=True
            )

            # Count rows that became invalid after
            # infinite values were converted to NaN
            invalid_mask = df.isnull().any(axis=1)

            invalid_count = int(invalid_mask.sum())

            invalid_rows += invalid_count

            # ------------------------------------------------
            # REMOVE INVALID ROWS
            # ------------------------------------------------

            df = df.dropna()

            # ------------------------------------------------
            # REMOVE EMPTY LABELS
            # ------------------------------------------------

            df = df[
                df[label_column].astype(str).str.strip() != ""
            ]

            # ------------------------------------------------
            # CREATE ROW HASH
            # ------------------------------------------------

            if not df.empty:

                row_hashes = pd.util.hash_pandas_object(
                    df,
                    index=False
                )

                keep_mask = []

                for row_hash in row_hashes:

                    hash_value = int(row_hash)

                    if hash_value in seen_hashes:
                        keep_mask.append(False)
                        duplicate_rows += 1
                    else:
                        seen_hashes.add(hash_value)
                        keep_mask.append(True)

                df = df.loc[keep_mask]

            # ------------------------------------------------
            # WRITE CLEANED DATA
            # ------------------------------------------------

            if not df.empty:

                cleaned_rows += len(df)

                df.to_csv(
                    output_file,
                    mode="w" if first_chunk else "a",
                    header=first_chunk,
                    index=False
                )

                first_chunk = False

            print(
                f"  Chunk {chunk_number}: "
                f"{len(df):,} cleaned rows"
            )

        # ----------------------------------------------------
        # FILE SUMMARY
        # ----------------------------------------------------

        print("\nFile completed.")

        print(f"Original rows : {total_rows:,}")
        print(f"Cleaned rows  : {cleaned_rows:,}")
        print(f"Missing/invalid rows encountered : {invalid_rows:,}")
        print(f"Duplicate rows removed : {duplicate_rows:,}")

        report_lines.append("-" * 70)
        report_lines.append(f"File: {input_file.name}")
        report_lines.append(f"Original rows: {total_rows:,}")
        report_lines.append(f"Cleaned rows: {cleaned_rows:,}")
        report_lines.append(
            f"Missing/invalid rows encountered: {invalid_rows:,}"
        )
        report_lines.append(
            f"Duplicate rows removed: {duplicate_rows:,}"
        )
        report_lines.append(
            f"Output: {output_file}"
        )
        report_lines.append("")

    except Exception as error:

        print("\nERROR while processing file:")
        print(error)

        report_lines.append(
            f"ERROR in {input_file.name}: {error}"
        )


# ============================================================
# SAVE REPORT
# ============================================================

report_lines.append("=" * 70)
report_lines.append("CLEANING COMPLETED")
report_lines.append("=" * 70)

report_file = REPORT_DIR / "cleaning_report.txt"

with open(report_file, "w", encoding="utf-8") as file:
    file.write("\n".join(report_lines))


print("\n" + "=" * 70)
print("DATASET CLEANING COMPLETED")
print("=" * 70)

print(f"\nCleaned files saved in:")
print(PROCESSED_DIR)

print("\nCleaning report saved at:")
print(report_file)