

import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import preprocess_answers


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "datasets" / "answer_similarity" / "student_answers.csv"

OUTPUT_FILE = (
    BASE_DIR / "modules" / "answer_similarity"
    / "results" / "similarity_results.csv"
)


def calculate_similarity(df):
    results = []

    for question_id, group in df.groupby("question_id"):

        group = group.reset_index(drop=True)

        if len(group) < 2:
            continue

        answers = group["answer"].tolist()

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(answers)

        similarity_matrix = cosine_similarity(tfidf_matrix)

        for i in range(len(group)):
            for j in range(i + 1, len(group)):

                score = similarity_matrix[i][j]

                results.append({
                    "student_pair": (
                        f'{group.loc[i, "student_id"]}-'
                        f'{group.loc[j, "student_id"]}'
                    ),
                    "question_id": question_id,
                    "similarity_score": round(float(score), 4),
                    "review_flag": score >= 0.80
                })

    return pd.DataFrame(results)


if __name__ == "__main__":

    data = pd.read_csv(INPUT_FILE)

    cleaned_data = preprocess_answers(data)

    result = calculate_similarity(cleaned_data)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(OUTPUT_FILE, index=False)

    print("\nStudent Answer Similarity Results:")
    print(result.to_string(index=False))

    print("\nResults saved successfully:", OUTPUT_FILE)


