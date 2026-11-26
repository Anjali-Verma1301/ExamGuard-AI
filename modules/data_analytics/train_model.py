
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "outputs" / "analytics" / "model_data"
MODEL_DIR = PROJECT_ROOT / "outputs" / "analytics" / "model"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

# Load prepared datasets
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

TARGET = "label"

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# Identify numeric and categorical columns
numeric_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("========== EXAMGUARD AI ==========")
print("STEP 3: RANDOM FOREST TRAINING")
print("==================================")
print(f"Numeric features: {len(numeric_columns)}")
print(f"Categorical features: {len(categorical_columns)}")

# Numeric preprocessing: fill missing values with the training median
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

# Categorical preprocessing: fill missing values and encode categories
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

# Apply the appropriate preprocessing to each feature type
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
])

# Build the complete model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )),
])

# Train only on training data
print("\nTraining model...")
model.fit(X_train, y_train)

# Evaluate on the held-out test data
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

print("\n--- Evaluation results ---")
print(f"Test accuracy: {accuracy:.4f}")

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Non-cheating (0)", "Cheating (1)"],
    zero_division=0,
))

print("Confusion matrix (actual rows, predicted columns):")
print(matrix)

# Save model and evaluation artifacts
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "random_forest_pipeline.joblib"
joblib.dump(model, model_path)

results = test_df.copy()
results["predicted_label"] = predictions
results["correct_prediction"] = (
    results[TARGET] == results["predicted_label"]
)

results_path = MODEL_DIR / "test_predictions.csv"
results.to_csv(results_path, index=False)

metrics_path = MODEL_DIR / "evaluation.txt"

with open(metrics_path, "w", encoding="utf-8") as report:
    report.write(f"Test accuracy: {accuracy:.4f}\n\n")
    report.write("Classification report:\n")
    report.write(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Non-cheating (0)", "Cheating (1)"],
        zero_division=0,
    ))
    report.write("\nConfusion matrix:\n")
    report.write(str(matrix))
    report.write("\n")

print("\n--- Saved files ---")
print(f"Trained pipeline: {model_path}")
print(f"Test predictions: {results_path}")
print(f"Evaluation report: {metrics_path}")
print("\nModel training completed.")
