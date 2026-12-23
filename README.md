# Name That LLM – Claude vs ChatGPT

## Team Members
- Malek Abu Snaineh
- Mohammed Taradah

## Project Goal
Classify whether a given AI text response was written by **Claude** (`0`) or **ChatGPT / GPT** (`1`).
All other models in the dataset are removed.

## Dataset
Kaggle: [Name That LLM – 13k API Responses with Provenance](https://www.kaggle.com/datasets/alisheryusufov/name-that-llm-13k-api-responses-with-provenance)

Download `train.csv` (or `train_competition_format.csv`) and place it in the same folder as `main.py`.

## Course Topics Used
- **Bayesian Classifier** (`MultinomialNB`) — hyperparameter: `alpha`
- **Logistic Regression** (`LogisticRegression`) — hyperparameter: `C`
- **Regularization** — controlled by `C` in Logistic Regression (smaller `C` = stronger regularization)
- **Cross Validation** — 5-fold CV (`cross_val_score`, `cv=5`)
- **ROC Analysis (AUC)** — main metric (`roc_auc` / `roc_auc_score`)
- **F1-score** — extra test metric (`f1_score`)

## Libraries Used
- `pandas`
- `scikit-learn`

## How to Run
```bash
pip install -r requirements.txt
python main.py
```
