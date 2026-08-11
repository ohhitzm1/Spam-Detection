# SMS Spam Classification — Project README

This folder contains a complete machine learning pipeline for classifying SMS
text messages as **spam** or **ham** (legitimate), built on the SMS Spam
Collection dataset (`spam.csv`).

## Files

| File | Description |
|---|---|
| `SMS_Spam_Classification_Report.docx` | Full technical report — EDA, methodology, results, model interpretation, and conclusions, with all charts and tables. Start here. |
| `spam_classification_pipeline.py` | Standalone Python script that reproduces the entire analysis: data cleaning, EDA, TF-IDF feature extraction, model training (Naive Bayes, Logistic Regression, Linear SVM), evaluation, and figure generation. |
| `spam_cleaned.csv` | Cleaned dataset used for modeling (duplicates removed, labels normalized, cleaned text column added). |
| `README.md` | This file. |

## Dataset

- **Source file:** `spam.csv` (SMS Spam Collection)
- **Raw size:** 5,572 labeled messages → 5,169 after removing 403 exact duplicates
- **Classes:** `ham` (legitimate, ~87%) and `spam` (~13%) — imbalanced, so
  precision/recall/F1 are used alongside accuracy throughout.

## Approach

This is a **text** dataset, so the pipeline uses a standard NLP approach
rather than a CNN (which is designed for image/grid data):

1. **Cleaning:** lowercasing, URL/long-number placeholders, punctuation
   stripped, whitespace normalized.
2. **Feature extraction:** TF-IDF vectorization (unigrams + bigrams, 5,000
   max features, min document frequency of 2).
3. **Modeling:** three classifiers trained and compared —
   Multinomial Naive Bayes, Logistic Regression, and Linear SVM — each
   evaluated with a held-out test set (80/20 stratified split) and 5-fold
   cross-validation.
4. **Evaluation:** accuracy, precision, recall, F1-score, confusion
   matrices, and ROC curves.
5. **Interpretation:** top TF-IDF features driving spam vs. ham predictions
   (via Logistic Regression coefficients).

## Results Summary

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Multinomial Naive Bayes | 97.78% | 100.00% | 82.44% | 90.38% |
| Logistic Regression | 98.55% | 99.15% | 89.31% | 93.98% |
| **Linear SVM (best)** | **98.65%** | 98.35% | 90.84% | **94.44%** |

**Linear SVM** gave the best overall balance of precision and recall.
**Naive Bayes** is the most conservative option, with perfect precision
(never misclassifies a real message as spam) at the cost of lower recall.

## How to Reproduce

Requirements: Python 3, `pandas`, `numpy`, `scikit-learn`, `matplotlib`,
`seaborn`.

```bash
pip install pandas numpy scikit-learn matplotlib seaborn

# Place spam.csv in the same directory, or update the path in the script
python spam_classification_pipeline.py
```

Running the script will:
- Print dataset summary statistics and model performance to the console
- Save all figures (`fig_*.png`) used in the report
- Save `clean_full.csv`, `summary.json`, and `results.json` with full
  numeric results

## Next Steps 

- Character-level n-grams to catch obfuscated spam (e.g. "fr33")
- Ensemble/stacking of Naive Bayes and SVM
- Transformer-based embeddings if a larger dataset becomes available
- Periodic retraining as spam patterns evolve
