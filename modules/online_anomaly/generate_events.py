import os
import random
from datetime import datetime, timedelta
import pandas as pd


def generate_synthetic_events(
    output_path="datasets/online/raw/exam_events_raw.csv",
    num_students=40,
    num_questions=20,
    exam_id="EXAM_2026_01",
    seed=42,
):
    random.seed(seed)
    start_time = datetime(2026, 12, 26, 10, 0, 0)
    rows = []

    for s in range(1, num_students + 1):
        student_id = f"STU_{s:03d}"
        current_time = start_time + timedelta(seconds=random.randint(0, 60))

        # Kuch students mein deliberately anomaly pattern add karein testing ke liye
        is_fast_student = s in (5, 18)          # Bahut fast submit
        is_frequent_changer = s in (12, 27)     # Baar-baar answer change
        is_repeater = s in (9, 33)              # Repeated attempts

        for q in range(1, num_questions + 1):
            question_id = f"Q_{q:02d}"

            # Normal vs fast time gap
            gap = random.randint(2, 6) if is_fast_student else random.randint(35, 110)
            current_time += timedelta(seconds=gap)

            # Answer change events
            changes = random.randint(3, 6) if is_frequent_changer else random.choice([0, 0, 1])
            for _ in range(changes):
                rows.append({
                    "exam_id": exam_id,
                    "student_id": student_id,
                    "event_type": "answer_change",
                    "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "question_id": question_id,
                })
                current_time += timedelta(seconds=random.randint(2, 10))

            # Repeated attempts
            if is_repeater and random.random() < 0.45:
                rows.append({
                    "exam_id": exam_id,
                    "student_id": student_id,
                    "event_type": "repeated_attempt",
                    "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "question_id": question_id,
                })
                current_time += timedelta(seconds=random.randint(3, 8))

            # Question submit event
            rows.append({
                "exam_id": exam_id,
                "student_id": student_id,
                "event_type": "submit",
                "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                "question_id": question_id,
            })

    # Synchronized submission pattern (2 students ek hi second mein submit karte hue)
    sync_time = (start_time + timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S")
    for sid in ("STU_007", "STU_008"):
        rows.append({
            "exam_id": exam_id,
            "student_id": sid,
            "event_type": "submit",
            "timestamp": sync_time,
            "question_id": "Q_10",
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["timestamp", "student_id"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Synthetic dataset saved: {output_path} ({len(df)} rows)")


if __name__ == "__main__":
    generate_synthetic_events()