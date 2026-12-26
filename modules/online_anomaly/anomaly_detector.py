import os
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_anomalies(
    input_path="datasets/online/raw/exam_events_raw.csv",
    output_path="outputs/online_anomaly_results.csv",
    contamination=0.05,
):
    # 1. Load raw data
    df = pd.read_csv(input_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(by=["exam_id", "student_id", "timestamp"]).reset_index(drop=True)

    # 2. Feature engineering
    # Har student ke pichhle event se time difference (seconds mein)
    df["time_diff_sec"] = (
        df.groupby(["exam_id", "student_id"])["timestamp"]
        .diff()
        .dt.total_seconds()
        .fillna(60.0)
    )

    # Same question par student ne kitni baar answer change kiya
    df["is_answer_change"] = (df["event_type"] == "answer_change").astype(int)
    df["answer_changes_per_q"] = df.groupby(
        ["exam_id", "student_id", "question_id"]
    )["is_answer_change"].transform("sum")

    # Repeated attempt flag
    df["is_repeated_attempt"] = (df["event_type"] == "repeated_attempt").astype(int)

    # Synchronized activity (ek hi second mein same question par kitne alag students active hain)
    df["sync_student_count"] = df.groupby(
        ["exam_id", "question_id", "timestamp"]
    )["student_id"].transform("nunique")

    feature_cols = [
        "time_diff_sec",
        "answer_changes_per_q",
        "is_repeated_attempt",
        "sync_student_count",
    ]
    X = df[feature_cols]

    # 3. Baseline Anomaly Detection Model (Isolation Forest)
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
    )
    preds = model.fit_predict(X)  # -1 = anomaly, 1 = normal
    raw_scores = model.decision_function(X)

    # Score ko 0 (normal) se 1 (high anomaly) ke beech scale karein
    min_s, max_s = raw_scores.min(), raw_scores.max()
    if max_s - min_s > 0:
        df["anomaly_score"] = ((max_s - raw_scores) / (max_s - min_s)).round(4)
    else:
        df["anomaly_score"] = 0.0

    # Direct "cheating" nahi, sirf human review flag
    df["review_flag"] = ["REVIEW_REQUIRED" if p == -1 else "NORMAL" for p in preds]

    # 4. Required output format
    output_cols = [
        "exam_id",
        "student_id",
        "anomaly_score",
        "event_type",
        "timestamp",
        "review_flag",
    ]
    out_df = df[output_cols].copy()
    out_df["timestamp"] = out_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out_df.to_csv(output_path, index=False)

    # 5. Summary stats
    total_events = len(out_df)
    flagged_events = (out_df["review_flag"] == "REVIEW_REQUIRED").sum()
    print(f"Total events analyzed : {total_events}")
    print(f"Flagged for review    : {flagged_events} ({flagged_events / total_events * 100:.2f}%)")
    print(f"Output saved to       : {output_path}")


if __name__ == "__main__":
    detect_anomalies()