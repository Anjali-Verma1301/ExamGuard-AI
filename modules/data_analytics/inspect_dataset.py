
from pathlib import Path
import pandas as pd

# Locate the cleaned research dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "online"
    / "processed"
    / "exam_behavior_cleaned.csv"
)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Check that your cleaned CSV exists."
    )

df = pd.read_csv(DATASET_PATH)

print("\n========== EXAMGUARD AI ==========")
print("DATASET INSPECTION REPORT")
print("==================================")

print(f"\nDataset path: {DATASET_PATH}")
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")

print("\n--- Column names ---")
for column in df.columns:
    print(f"- {column}")

print("\n--- Column data types ---")
print(df.dtypes.to_string())

print("\n--- Missing values by column ---")
missing = df.isnull().sum()
print(missing[missing > 0].to_string() or "No missing values")

print("\n--- Possible target columns ---")
for column in df.columns:
    name = column.lower().strip()
    if any(word in name for word in ["label", "target", "class"]):
        print(f"\nColumn: {column}")
        print("Unique values:", df[column].nunique(dropna=True))
        print(df[column].value_counts(dropna=False).to_string())

print("\n--- First five rows ---")
print(df.head().to_string(index=False))

print("\nInspection completed.")
