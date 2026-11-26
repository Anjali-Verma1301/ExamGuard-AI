
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "outputs" / "analytics" / "model"
DATA_DIR = PROJECT_ROOT / "outputs" / "analytics" / "model_data"
CHART_DIR = PROJECT_ROOT / "outputs" / "analytics" / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

# Load saved model and test data
model = joblib.load(MODEL_DIR / "random_forest_pipeline.joblib")
test_df = pd.read_csv(DATA_DIR / "test.csv")

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]

predictions = model.predict(X_test)

# Chart 1: Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Non-cheating (0)", "Cheating (1)"],
    cmap="Blues",
    values_format="d",
)

plt.title("ExamGuard AI - Confusion Matrix")
plt.tight_layout()
plt.savefig(CHART_DIR / "confusion_matrix.png", dpi=200)
plt.close()

# Chart 2: Top 10 feature importances
importance_path = MODEL_DIR / "feature_importance.csv"
importance_df = pd.read_csv(importance_path).head(10)
importance_df = importance_df.sort_values("importance")

plt.figure(figsize=(10, 6))
plt.barh(importance_df["feature"], importance_df["importance"])
plt.xlabel("Feature importance")
plt.title("ExamGuard AI - Top 10 Model Features")
plt.tight_layout()
plt.savefig(CHART_DIR / "top_features.png", dpi=200)
plt.close()

# Chart 3: Actual class distribution
label_counts = y_test.value_counts().sort_index()

plt.figure(figsize=(7, 5))
plt.bar(
    ["Non-cheating (0)", "Cheating (1)"],
    [label_counts.get(0, 0), label_counts.get(1, 0)],
)
plt.ylabel("Number of records")
plt.title("Test Dataset Label Distribution")
plt.tight_layout()
plt.savefig(CHART_DIR / "label_distribution.png", dpi=200)
plt.close()

print("All charts generated successfully.")

for chart in sorted(CHART_DIR.glob("*.png")):
    print(chart)
