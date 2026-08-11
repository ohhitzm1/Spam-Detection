"""
SMS Spam Classification Pipeline
=================================
Loads the SMS Spam Collection dataset, performs EDA, cleans text,
trains and compares multiple ML classifiers (Multinomial Naive Bayes,
Logistic Regression, Linear SVM) using TF-IDF features, evaluates them,
and saves all figures + metrics needed for the report.
"""
import re
import string
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report,
                              roc_curve, auc, precision_recall_curve)
from sklearn.calibration import CalibratedClassifierCV

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150
OUT = "/home/claude/work"

# ----------------------------------------------------------------------
# 1. LOAD & CLEAN
# ----------------------------------------------------------------------
df = pd.read_csv("/mnt/user-data/uploads/spam.csv", encoding="latin-1")
df = df[["v1", "v2"]].copy()
df.columns = ["label", "text"]
df = df.dropna(subset=["text"]).reset_index(drop=True)
df["label"] = df["label"].str.strip().str.lower()

n_total_raw = len(df)
n_dupes = df.duplicated().sum()
df = df.drop_duplicates().reset_index(drop=True)
n_total = len(df)

df["label_bin"] = (df["label"] == "spam").astype(int)

# basic length / word-count features (pre-clean, for EDA)
df["char_count"] = df["text"].apply(len)
df["word_count"] = df["text"].apply(lambda t: len(t.split()))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\b\d{5,}\b", " numtoken ", text)          # long digit strings (phone/codes)
    text = re.sub(r"[^a-z0-9\s]", " ", text)                    # strip punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)

df.to_csv(f"{OUT}/clean_full.csv", index=False)

# ----------------------------------------------------------------------
# 2. EDA FIGURES
# ----------------------------------------------------------------------
# 2a. Class distribution
fig, ax = plt.subplots(figsize=(5.5, 4))
counts = df["label"].value_counts()
colors = ["#4C72B0", "#DD8452"]
ax.bar(counts.index, counts.values, color=colors)
for i, v in enumerate(counts.values):
    ax.text(i, v + 30, f"{v} ({v/len(df)*100:.1f}%)", ha="center", fontweight="bold")
ax.set_title("Class Distribution: Ham vs. Spam")
ax.set_ylabel("Number of Messages")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_class_dist.png")
plt.close()

# 2b. Message length distribution by class
fig, ax = plt.subplots(figsize=(6.5, 4))
sns.histplot(data=df, x="char_count", hue="label", bins=40, kde=True,
             palette={"ham": "#4C72B0", "spam": "#DD8452"}, ax=ax, element="step")
ax.set_title("Message Length (characters) by Class")
ax.set_xlabel("Character Count")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_length_dist.png")
plt.close()

# 2c. Word count boxplot
fig, ax = plt.subplots(figsize=(5.5, 4))
sns.boxplot(data=df, x="label", y="word_count", hue="label",
            palette={"ham": "#4C72B0", "spam": "#DD8452"}, legend=False, ax=ax)
ax.set_title("Word Count Distribution by Class")
ax.set_xlabel("")
ax.set_ylabel("Word Count")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_wordcount_box.png")
plt.close()

# 2d. Top tokens per class (bar charts instead of wordcloud, no extra deps)
def top_tokens(texts, n=15):
    cv = CountVectorizer(stop_words="english", max_features=2000)
    X = cv.fit_transform(texts)
    freqs = np.asarray(X.sum(axis=0)).ravel()
    vocab = np.array(cv.get_feature_names_out())
    order = np.argsort(freqs)[::-1][:n]
    return vocab[order], freqs[order]

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, lab, color in zip(axes, ["ham", "spam"], ["#4C72B0", "#DD8452"]):
    words, freqs = top_tokens(df.loc[df["label"] == lab, "clean_text"])
    ax.barh(words[::-1], freqs[::-1], color=color)
    ax.set_title(f"Top 15 Tokens — {lab.upper()}")
    ax.set_xlabel("Frequency")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_top_tokens.png")
plt.close()

# ----------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT + VECTORIZATION
# ----------------------------------------------------------------------
X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    df["clean_text"], df["label_bin"], test_size=0.2, random_state=42, stratify=df["label_bin"]
)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
X_train = tfidf.fit_transform(X_train_txt)
X_test = tfidf.transform(X_test_txt)

# ----------------------------------------------------------------------
# 4. TRAIN MODELS
# ----------------------------------------------------------------------
models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=10),
    "Linear SVM": LinearSVC(C=1.0),
}

results = {}
roc_data = {}
proba_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")

    results[name] = {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "cv_f1_mean": cv_scores.mean(), "cv_f1_std": cv_scores.std(),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "report": classification_report(y_test, y_pred, target_names=["ham", "spam"], output_dict=True),
    }

    # probability / decision scores for ROC
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)
    fpr, tpr, _ = roc_curve(y_test, scores)
    roc_data[name] = (fpr, tpr, auc(fpr, tpr))

with open(f"{OUT}/results.json", "w") as f:
    json.dump(results, f, indent=2)

# ----------------------------------------------------------------------
# 5. EVALUATION FIGURES
# ----------------------------------------------------------------------
# 5a. Confusion matrices (all 3 models)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, res) in zip(axes, results.items()):
    cm = np.array(res["confusion_matrix"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_confusion_matrices.png")
plt.close()

# 5b. Metric comparison bar chart
fig, ax = plt.subplots(figsize=(7.5, 4.5))
metric_names = ["accuracy", "precision", "recall", "f1"]
x = np.arange(len(metric_names))
width = 0.25
for i, (name, res) in enumerate(results.items()):
    vals = [res[m] for m in metric_names]
    ax.bar(x + i * width, vals, width, label=name)
ax.set_xticks(x + width)
ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-Score"])
ax.set_ylim(0.85, 1.01)
ax.set_title("Model Performance Comparison (Test Set)")
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_metric_comparison.png")
plt.close()

# 5c. ROC curves
fig, ax = plt.subplots(figsize=(6, 5))
for name, (fpr, tpr, roc_auc) in roc_data.items():
    ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random Guess")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves")
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_roc_curves.png")
plt.close()

# 5d. Top predictive features (Logistic Regression coefficients)
lr = models["Logistic Regression"]
feature_names = np.array(tfidf.get_feature_names_out())
coefs = lr.coef_[0]
top_spam_idx = np.argsort(coefs)[::-1][:15]
top_ham_idx = np.argsort(coefs)[:15]

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
axes[0].barh(feature_names[top_spam_idx][::-1], coefs[top_spam_idx][::-1], color="#DD8452")
axes[0].set_title("Top 15 Features → SPAM")
axes[1].barh(feature_names[top_ham_idx][::-1], coefs[top_ham_idx][::-1], color="#4C72B0")
axes[1].set_title("Top 15 Features → HAM")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_top_features.png")
plt.close()

# ----------------------------------------------------------------------
# 6. SUMMARY STATS FOR REPORT TEXT
# ----------------------------------------------------------------------
summary = {
    "n_total_raw": int(n_total_raw),
    "n_dupes": int(n_dupes),
    "n_total": int(n_total),
    "n_train": int(X_train.shape[0]),
    "n_test": int(X_test.shape[0]),
    "n_ham": int((df['label'] == 'ham').sum()),
    "n_spam": int((df['label'] == 'spam').sum()),
    "pct_spam": float((df['label'] == 'spam').mean() * 100),
    "vocab_size": int(len(tfidf.get_feature_names_out())),
    "avg_len_ham": float(df.loc[df['label']=='ham', 'char_count'].mean()),
    "avg_len_spam": float(df.loc[df['label']=='spam', 'char_count'].mean()),
}
with open(f"{OUT}/summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("DONE")
print(json.dumps(summary, indent=2))
for name, res in results.items():
    print(name, {k: round(v,4) if isinstance(v,float) else v for k,v in res.items() if k in ["accuracy","precision","recall","f1","cv_f1_mean","cv_f1_std"]})
