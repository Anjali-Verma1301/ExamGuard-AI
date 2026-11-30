# Answer Similarity Analysis – Evaluation Report

## 1. Objective
To compare student answers for the same question using TF-IDF and Cosine Similarity.

## 2. Testing Dataset
- Total student answers: 7
- Questions tested: 2
- Student pairs compared: 9
- Dataset type: Sample test data

## 3. Results
- Total pairs flagged for manual review: 2
- Maximum similarity score: 1.0000
- Minimum similarity score: 0.0704
- Similarity threshold: 0.80

## 4. Observations
- Identical answers received a similarity score of 1.0.
- Similar answers received relatively high similarity scores.
- Different answers generally received lower similarity scores.
- Two student pairs crossed the review threshold.

## 5. Limitations
- Testing was performed on a small sample dataset.
- TF-IDF may not identify all paraphrased answers.
- The threshold is preliminary and requires further evaluation.

## 6. Conclusion
The Answer Similarity module successfully compares student answers and generates similarity scores. Highly similar answer pairs are flagged for manual review. These flags do not prove cheating.