from pathlib import Path
import pandas as pd
import numpy as np


# Folder containing the raw CIC-IDS2017 CSV files
DATA_DIR = Path("data/raw")

# Number of rows processed at one time
CHUNK_SIZE = 100_000


def profile_file(file_path):
    print("\n" + "=" * 60)
    print(f"File: {file_path.name}")
    print("=" * 60)

    total_rows = 0
    total_missing = 0
    total_invalid = 0
    total_duplicates = 0

    first_columns = None
    label_counts = {}

    chunk_number = 0

    try:
        # Read the CSV file in smaller chunks
        for df in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):

            chunk_number += 1

            # Store column names from the first chunk
            if first_columns is None:
                first_columns = list(df.columns)

            # Count rows
            total_rows += len(df)

            # Count missing values
            total_missing += int(df.isna().sum().sum())

            # Count duplicate rows inside this chunk
            total_duplicates += int(df.duplicated().sum())

            # Check numeric columns for infinite values
            numeric_data = df.select_dtypes(include=np.number)

            if not numeric_data.empty:
                total_invalid += int(
                    np.isinf(numeric_data.to_numpy()).sum()
                )

            # Find Label column even if spaces/capitalization differ
            label_column = None

            for column in df.columns:
                if str(column).strip().lower() == "label":
                    label_column = column
                    break

            # Count labels
            if label_column is not None:

                labels = (
                    df[label_column]
                    .astype(str)
                    .str.strip()
                    .replace("nan", np.nan)
                    .dropna()
                )

                counts = labels.value_counts()

                for label, count in counts.items():
                    label_counts[label] = (
                        label_counts.get(label, 0)
                        + int(count)
                    )

            # Show progress every 5 chunks
            if chunk_number % 5 == 0:
                print(
                    f"Processed chunks: {chunk_number} | "
                    f"Rows processed: {total_rows:,}"
                )

        # Final statistics
        print("\nFinal statistics:")
        print(f"Rows: {total_rows:,}")
        print(f"Columns: {len(first_columns)}")
        print(f"Missing values: {total_missing:,}")
        print(f"Duplicate rows: {total_duplicates:,}")
        print(f"Infinite/invalid numeric values: {total_invalid:,}")

        # Show label distribution
        print("\nLabel distribution:")

        if label_counts:
            for label, count in sorted(
                label_counts.items(),
                key=lambda x: x[1],
                reverse=True
            ):
                print(f"  {label}: {count:,}")
        else:
            print("  Label column not found.")

    except Exception as error:
        print("\nERROR:")
        print(f"Could not process: {file_path.name}")
        print(error)


def main():

    print("=" * 60)
    print("CIC-IDS2017 DATASET PROFILING")
    print("=" * 60)

    csv_files = sorted(DATA_DIR.glob("*.csv"))

    print(f"\nCSV files found: {len(csv_files)}")

    if not csv_files:
        print("No CSV files found in data/raw")
        return

    for file_path in csv_files:
        profile_file(file_path)

    print("\n" + "=" * 60)
    print("PROFILING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()