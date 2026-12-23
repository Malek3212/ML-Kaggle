# Name That LLM (Claude vs ChatGPT) - Machine Learning Project
# Team: Malek Abu Snaineh, Mohammed Taradah

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# 1. Load the dataset file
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

# Count rows for each group
total_rows = len(data)
claude_count = (data["label"] == 0).sum()
chatgpt_count = (data["label"] == 1).sum()
claude_models = sorted(data[data["label"] == 0]["model"].unique())
chatgpt_models = sorted(data[data["label"] == 1]["model"].unique())

print("=" * 55)
print("   Name That LLM: Claude vs ChatGPT")
print("=" * 55)
print(f"Total rows   : {total_rows}")
print(f"Claude  (0)  : {claude_count} ({claude_count / total_rows * 100:.1f}%)")
print(f"ChatGPT (1)  : {chatgpt_count} ({chatgpt_count / total_rows * 100:.1f}%)")
print(f"Claude types : {', '.join(claude_models)}")
print(f"GPT types    : {', '.join(chatgpt_models)}")

# 3. Set input (X) and target (y)
X = data["text"]
y = data["label"]

# Split data: 80% for training, 20% for final test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Model 1: Bayesian Classifier (Naive Bayes)
# Test different values of alpha (smoothing)
nb_alphas = [0.1, 0.5, 1.0, 2.0]
best_nb_score = 0
best_nb_alpha = None

print("\n[1] Naive Bayes (5-Fold Cross Validation)")
print("-" * 40)
print(f"{'alpha':<12} {'Mean ROC-AUC':>15}")
for alpha in nb_alphas:
    # Turn text into numbers, then run Naive Bayes
    model = make_pipeline(
        TfidfVectorizer(max_features=5000, stop_words="english"),
        MultinomialNB(alpha=alpha),
    )

    # Use 5-fold cross validation with ROC-AUC score
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    mean_score = scores.mean()

    print(f"{alpha:<12} {mean_score:>15.4f}")

    # Save the best alpha value
    if mean_score > best_nb_score:
        best_nb_score = mean_score
        best_nb_alpha = alpha

print(f"Best alpha   : {best_nb_alpha} (CV ROC-AUC = {best_nb_score:.4f})")

# 5. Model 2: Logistic Regression with Regularization
# In scikit-learn 1.10+, alpha replaces C (larger alpha = stronger regularization)
lr_alphas = [0.1, 0.2, 1.0, 10.0]
best_lr_score = 0
best_lr_alpha = None

print("\n[2] Logistic Regression (5-Fold Cross Validation)")
print("-" * 40)
print(f"{'alpha':<12} {'Mean ROC-AUC':>15}")
for alpha in lr_alphas:
    # Turn text into numbers, then run Logistic Regression
    model = make_pipeline(
        TfidfVectorizer(max_features=5000, stop_words="english"),
        LogisticRegression(alpha=alpha, max_iter=1000),
    )

    # Use 5-fold cross validation with ROC-AUC score
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    mean_score = scores.mean()

    print(f"{alpha:<12} {mean_score:>15.4f}")

    # Save the best alpha value
    if mean_score > best_lr_score:
        best_lr_score = mean_score
        best_lr_alpha = alpha

print(f"Best alpha   : {best_lr_alpha} (CV ROC-AUC = {best_lr_score:.4f})")

# 6. Train the best models on all training data and evaluate on test data
best_nb = make_pipeline(
    TfidfVectorizer(max_features=5000, stop_words="english"),
    MultinomialNB(alpha=best_nb_alpha),
)
best_nb.fit(X_train, y_train)
nb_probs = best_nb.predict_proba(X_test)[:, 1]
nb_preds = best_nb.predict(X_test)
nb_test_auc = roc_auc_score(y_test, nb_probs)
nb_test_f1 = f1_score(y_test, nb_preds, average="macro")

best_lr = make_pipeline(
    TfidfVectorizer(max_features=5000, stop_words="english"),
    LogisticRegression(alpha=best_lr_alpha, max_iter=1000),
)
best_lr.fit(X_train, y_train)
lr_probs = best_lr.predict_proba(X_test)[:, 1]
lr_preds = best_lr.predict(X_test)
lr_test_auc = roc_auc_score(y_test, lr_probs)
lr_test_f1 = f1_score(y_test, lr_preds, average="macro")

# 7. Print clean final comparison table
print("\n" + "=" * 55)
print("   Final Test Results (Claude vs ChatGPT)")
print("=" * 55)
print(f"{'Model':<22} {'alpha':<8} {'ROC-AUC':<10} {'F1 (macro)':<10}")
print("-" * 55)
print(f"{'Naive Bayes':<22} {best_nb_alpha:<8} {nb_test_auc:<10.4f} {nb_test_f1:<10.4f}")
print(f"{'Logistic Regression':<22} {best_lr_alpha:<8} {lr_test_auc:<10.4f} {lr_test_f1:<10.4f}")
print("-" * 55)

if lr_test_auc > nb_test_auc:
    print("Winner (by ROC-AUC)  : Logistic Regression")
else:
    print("Winner (by ROC-AUC)  : Naive Bayes")
print("=" * 55)
