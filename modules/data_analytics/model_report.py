
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "outputs" / "analytics" / "model"
DATA_DIR = ROOT / "outputs" / "analytics" / "model_data"

model = joblib.load(MODEL_DIR / "random_forest_pipeline.joblib")
test_df = pd.read_csv(DATA_DIR / "test.csv")

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]
predictions = model.predict(X_test)

report = []

report.append("EXAMGUARD AI - MODEL EVALUATION REPORT")
report.append("=" * 45)
report.append(f"Total cleaned records: 5424")
report.append(f"Training records: 4339")
report.append(f"Testing records: {len(test_df)}")
report.append(f"Input features: {len(X_test.columns)}")
report.append("")
report.append(f"Test accuracy: {accuracy_score(y_test, predictions):.4%}")
report.append("")
report.append("Classification report:")
report.append(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Non-cheating (0)", "Cheating (1)"],
        zero_division=0,
    )
)
report.append("Confusion matrix:")
report.append(str(confusion_matrix(y_test, predictions, labels=[0, 1])))
report.append("")
report.append("LIMITATIONS")
report.append("- Results depend on the quality and representativeness of the dataset.")
report.append("- A random split may overestimate performance if related video frames")
report.append("  occur in both training and test sets.")
report.append("- Model predictions are indicators for review, not proof of cheating.")
report.append("- Independent validation on appropriately separated data is needed.")

output_path = MODEL_DIR / "model_report.txt"
output_path.write_text("\n".join(report), encoding="utf-8")

print("\n".join(report))
print(f"\nReport saved to: {output_path}")
