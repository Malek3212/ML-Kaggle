# Name That LLM – Claude vs ChatGPT

## Team Members
- Malek Abu Snaineh
- Mohammed Taradah

## Project Goal
Classify whether a given AI text response was written by **Claude** (`0`) or **ChatGPT / GPT** (`1`).
All other models in the dataset are removed.

Because the dataset is imbalanced (**16.1% Claude** vs **83.9% ChatGPT**), we evaluate with **ROC-AUC** and **F1 (macro)** instead of Accuracy.

## Dataset
Kaggle: [Name That LLM – 13k API Responses with Provenance](https://www.kaggle.com/datasets/alisheryusufov/name-that-llm-13k-api-responses-with-provenance)

Download `train.csv` (or `train_competition_format.csv`) and place it in the same folder as `main.py`.

## Course Topics Used
- **Bayesian Classifier** (`MultinomialNB`) — hyperparameter: `alpha`
- **Logistic Regression** (`LogisticRegression`) — hyperparameter: `alpha` (regularization strength in `scikit-learn 1.10+`, replacing `C`; larger `alpha` = stronger regularization)
- **Regularization** — tested across `alpha = [0.1, 0.2, 1.0, 10.0]`
- **Cross Validation** — 5-fold CV (`cross_val_score`, `cv=5`)
- **ROC Analysis (AUC)** — main metric (`roc_auc` / `roc_auc_score`)
- **F1-score (macro)** — extra test metric (`f1_score(..., average="macro")`)

## Results (8,379 rows: 1,346 Claude, 7,033 ChatGPT)

| Model | Best `alpha` | 5-Fold CV ROC-AUC | Test ROC-AUC | Test F1 (macro) |
| --- | :---: | :---: | :---: | :---: |
| Naive Bayes | `0.5` | `0.8641` | `0.8817` | `0.5962` |
| **Logistic Regression** | `0.2` | `0.9092` | **`0.9216`** | **`0.7741`** |

## Libraries Used
- `pandas`
- `scikit-learn` (1.10+)

## How to Run
```bash
pip install -r requirements.txt
python main.py
```
