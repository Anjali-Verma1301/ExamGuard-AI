
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "outputs" / "analytics" / "model_data"
MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "analytics"
    / "model"
    / "random_forest_pipeline.joblib"
)

import joblib

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

TARGET = "label"
feature_columns = [
    column for column in train_df.columns if column != TARGET
]

print("========== MODEL VALIDATION ==========")

# 1. Check exact feature-row overlap across the split
train_features = train_df[feature_columns].copy()
test_features = test_df[feature_columns].copy()

overlap = test_features.merge(
    train_features.drop_duplicates(),
    on=feature_columns,
    how="inner",
)

print("\n--- Exact feature-row overlap ---")
print(f"Matching test rows: {len(overlap)}")
print("If zero, no exact feature-row overlap was found.")

# 2. Check the label distribution
print("\n--- Label distribution ---")
print("Training:")
print(train_df[TARGET].value_counts(normalize=True).sort_index())
print("\nTesting:")
print(test_df[TARGET].value_counts(normalize=True).sort_index())

# 3. Inspect feature importance
model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
importances = classifier.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances,
}).sort_values("importance", ascending=False)

print("\n--- Top 15 model features ---")
print(importance_df.head(15).to_string(index=False))

# Save the full feature-importance report
output_path = (
    PROJECT_ROOT
    / "outputs"
    / "analytics"
    / "model"
    / "feature_importance.csv"
)

importance_df.to_csv(output_path, index=False)

print(f"\nFull feature report saved to: {output_path}")
print("\nValidation checks completed.")
print("These checks do not by themselves prove generalization.")
