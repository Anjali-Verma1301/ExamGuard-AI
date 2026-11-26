
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "online"
    / "processed"
    / "exam_behavior_cleaned.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "analytics" / "model_data"

TARGET = "label"

# Load the cleaned dataset
df = pd.read_csv(DATASET_PATH)

print("========== EXAMGUARD AI ==========")
print("STEP 2: DATA PREPARATION")
print("==================================")

# Validate the dataset
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' was not found.")

if df[TARGET].isnull().any():
    raise ValueError("The target contains missing values.")

if set(df[TARGET].unique()) != {0, 1}:
    raise ValueError("Expected target labels 0 and 1.")

# Separate input features and target
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Split data while preserving the class proportions
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Recombine each split so the target stays with its features
train_data = X_train.copy()
train_data[TARGET] = y_train

test_data = X_test.copy()
test_data[TARGET] = y_test

# Save the splits without modifying the original dataset
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_path = OUTPUT_DIR / "train.csv"
test_path = OUTPUT_DIR / "test.csv"

train_data.to_csv(train_path, index=False)
test_data.to_csv(test_path, index=False)

print(f"\nTotal records: {len(df)}")
print(f"Training records: {len(train_data)}")
print(f"Testing records: {len(test_data)}")
print(f"Input features: {X.shape[1]}")

print("\nTraining label distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting label distribution:")
print(y_test.value_counts().sort_index())

print("\nMissing values in training features:")
print(X_train.isnull().sum()[X_train.isnull().sum() > 0])

print("\nMissing values in testing features:")
print(X_test.isnull().sum()[X_test.isnull().sum() > 0])

print("\nSaved training data:", train_path)
print("Saved testing data:", test_path)
print("\nData preparation completed successfully.")
