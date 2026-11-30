

import re
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "datasets" / "answer_similarity" / "student_answers.csv"


def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess_answers(df):
    required_columns = ["student_id", "question_id", "answer"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    df = df.copy()
    df["answer"] = df["answer"].apply(clean_text)
    df = df[df["answer"] != ""]

    return df


if __name__ == "__main__":
    data = pd.read_csv(INPUT_FILE)

    cleaned_data = preprocess_answers(data)

    print("Preprocessed Student Answers:")
    print(cleaned_data.to_string(index=False))

    print("\nTotal answers processed:", len(cleaned_data))
