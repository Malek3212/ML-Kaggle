# Name That LLM (Claude vs ChatGPT) - Machine Learning Project
# Team: Malek Abu Snaineh, Mohammed Taradah

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# 1. Load the dataset file (you can also use train_competition_format.csv)
data = pd.read_csv("train.csv")

# Keep only the text and model columns, and remove empty rows
data = data[["text", "model"]].dropna()

# 2. Keep only Claude and ChatGPT (GPT) rows, remove all other rows
model_names = data["model"].str.lower()
is_claude = model_names.str.contains("claude")
is_gpt = model_names.str.contains("gpt")
data = data[is_claude | is_gpt].copy()

# Create simple binary labels: 0 = Claude, 1 = ChatGPT
data["label"] = data["model"].str.lower().apply(
    lambda name: 0 if "claude" in name else 1
)

# Print basic info about the filtered dataset
print("Total rows (Claude + ChatGPT):", len(data))
print("Claude rows (0):", (data["label"] == 0).sum())
print("ChatGPT rows (1):", (data["label"] == 1).sum())
print("Kept model names:", sorted(data["model"].unique()))

# 3. Set input (X) and target (y)
X = data["text"]
y = data["label"]

# Split data: 80% for training, 20% for final test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Model 1: Bayesian Classifier (Naive Bayes)
# Test different values of alpha (smoothing)
alpha_values = [0.1, 0.5, 1.0, 2.0]
best_nb_score = 0
best_nb_alpha = None

print("\n--- Model 1: Naive Bayes (5-Fold CV ROC-AUC) ---")
for alpha in alpha_values:
    # Turn text into numbers, then run Naive Bayes
    model = make_pipeline(
        TfidfVectorizer(max_features=5000, stop_words="english"),
        MultinomialNB(alpha=alpha),
    )

    # Use 5-fold cross validation with ROC-AUC score
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    mean_score = scores.mean()

    print(f"alpha = {alpha} -> Mean ROC-AUC = {mean_score:.4f}")

    # Save the best alpha value
    if mean_score > best_nb_score:
        best_nb_score = mean_score
        best_nb_alpha = alpha

print(f"Best Naive Bayes: alpha = {best_nb_alpha}, ROC-AUC = {best_nb_score:.4f}")

# 5. Model 2: Logistic Regression with Regularization
# Test different values of C (smaller C means stronger regularization)
c_values = [0.1, 1.0, 5.0, 10.0]
best_lr_score = 0
best_lr_c = None

print("\n--- Model 2: Logistic Regression (5-Fold CV ROC-AUC) ---")
for c in c_values:
    # Turn text into numbers, then run Logistic Regression
    model = make_pipeline(
        TfidfVectorizer(max_features=5000, stop_words="english"),
        LogisticRegression(C=c, max_iter=1000),
    )

    # Use 5-fold cross validation with ROC-AUC score
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    mean_score = scores.mean()

    print(f"C = {c} -> Mean ROC-AUC = {mean_score:.4f}")

    # Save the best C value
    if mean_score > best_lr_score:
        best_lr_score = mean_score
        best_lr_c = c

print(f"Best Logistic Regression: C = {best_lr_c}, ROC-AUC = {best_lr_score:.4f}")

# 6. Train the best models on all training data and check test data
best_nb = make_pipeline(
    TfidfVectorizer(max_features=5000, stop_words="english"),
    MultinomialNB(alpha=best_nb_alpha),
)
best_nb.fit(X_train, y_train)
nb_probs = best_nb.predict_proba(X_test)[:, 1]
nb_preds = best_nb.predict(X_test)
nb_test_auc = roc_auc_score(y_test, nb_probs)
nb_test_f1 = f1_score(y_test, nb_preds)

best_lr = make_pipeline(
    TfidfVectorizer(max_features=5000, stop_words="english"),
    LogisticRegression(C=best_lr_c, max_iter=1000),
)
best_lr.fit(X_train, y_train)
lr_probs = best_lr.predict_proba(X_test)[:, 1]
lr_preds = best_lr.predict(X_test)
lr_test_auc = roc_auc_score(y_test, lr_probs)
lr_test_f1 = f1_score(y_test, lr_preds)

# 7. Show final comparison on test data (ROC-AUC and F1-score)
print("\n--- Final Test Results (Claude vs ChatGPT) ---")
print(
    f"Naive Bayes (alpha={best_nb_alpha}):       "
    f"ROC-AUC = {nb_test_auc:.4f}, F1 = {nb_test_f1:.4f}"
)
print(
    f"Logistic Regression (C={best_lr_c}): "
    f"ROC-AUC = {lr_test_auc:.4f}, F1 = {lr_test_f1:.4f}"
)

if lr_test_auc > nb_test_auc:
    print("Winner (by ROC-AUC): Logistic Regression")
else:
    print("Winner (by ROC-AUC): Naive Bayes")
