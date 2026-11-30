# Answer Similarity Analysis – Evaluation Report

## 1. Objective

The objective of this module is to compare student responses to the same question using TF-IDF vectorization and Cosine Similarity.

The module identifies highly similar answer pairs and flags them for manual review. Similarity scores are indicators for further investigation, not proof of cheating.

## 2. Testing Dataset

- Dataset: ASAG (Automated Short Answer Grading) Dataset
- Total usable responses: 607
- Unique questions: 17
- Dataset type: Short-answer response dataset
- Generated response IDs: R001 to R607
- Preprocessing: Removed records with missing student answers.
- Input file: `datasets/answer_similarity/asag_processed.csv`

Note: Generated response IDs are used because the dataset does not provide actual student IDs for this module.

## 3. Methodology

1. Responses are grouped according to question ID.
2. TF-IDF converts answer text into numerical feature vectors.
3. Cosine Similarity calculates the similarity between response pairs belonging to the same question.
4. Pairs with similarity scores greater than or equal to 0.80 are flagged for manual review.

## 4. Evaluation Results

- Total response pairs compared: 10,571
- Unique questions analyzed: 17
- Pairs flagged for manual review: 2
- Maximum similarity score: 0.8964
- Similarity threshold: 0.80

### Top Similarity Results

| Student Pair | Question ID | Similarity | Review Flag |
|---|---:|---:|---|
| R205-R206 | 6 | 0.8964 | True |
| R164-R171 | 5 | 0.8045 | True |
| R276-R281 | 8 | 0.7172 | False |
| R260-R276 | 8 | 0.6971 | False |
| R014-R018 | 1 | 0.6468 | False |

## 5. Observations

- The module successfully compared responses belonging to the same question.
- A total of 10,571 response pairs were evaluated.
- Two pairs crossed the predefined similarity threshold of 0.80.
- The highest observed similarity score was 0.8964.
- Highly similar responses can be selected for further human investigation.

## 6. Limitations

- The ASAG dataset is designed for short-answer grading, not as a labeled cheating or collusion detection dataset.
- Generated response IDs do not represent actual student identities.
- TF-IDF may not identify all semantically similar or paraphrased answers.
- The 0.80 threshold is preliminary and requires validation on suitable data.
- Similarity alone cannot establish whether students collaborated or cheated.
- Accuracy, precision, recall and F1-score cannot be reliably calculated without suitable ground-truth collusion labels.

## 7. Future Improvements

- Test semantic similarity methods such as Sentence-BERT.
- Evaluate matching unusual phrases and identical incorrect answers.
- Validate the threshold using an appropriately labeled dataset.
- Integrate similarity results with other examination anomaly indicators.
- Provide a human-review interface through the project dashboard.

## 8. Conclusion

The Answer Similarity Analysis module successfully processes 607 responses across 17 questions and generates 10,571 pairwise similarity comparisons using TF-IDF and Cosine Similarity.

Two response pairs crossed the predefined threshold of 0.80 and were flagged for manual review.

The module provides a baseline approach for identifying unusually similar responses. Its results should be treated as review indicators rather than definitive evidence of cheating.