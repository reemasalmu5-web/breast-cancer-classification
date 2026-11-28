# Breast Cancer Classification (Benign vs Malignant)

DS-471 Machine Learning Project.
Dataset: **UCI Breast Cancer Wisconsin (Diagnostic)** (569 samples, 30 numeric features), loaded with `sklearn.datasets.load_breast_cancer`.
Goal: classify a tumor as benign or malignant.

## Models
- Decision Tree
- Random Forest
- Neural Network (MLPClassifier)

## Project structure
```
breast_cancer_classification.ipynb   # full code (run in Google Colab)
figures/                             # plots created by the notebook
results/                             # result tables (csv) created by the notebook
DS471_Project_Report.docx / .pdf     # project report
```
The `figures/` and `results/` folders are created automatically when the notebook is run.

## How to run
1. Open `breast_cancer_classification.ipynb` in Google Colab (File > Upload notebook).
2. Run all cells (Runtime > Run all). No dataset file is needed. Running takes a few minutes because of the grid searches.

## Workflow
1. Data understanding, cleaning (missing values, duplicates, outliers), EDA.
2. Split: 70% training, 15% validation, 15% test (stratified, `random_state=42`).
3. Feature engineering (removing highly correlated features was tested) and scaling (fitted on training data only).
4. Hyperparameter optimization with `GridSearchCV` (5-fold cross-validation on the training set, F1-score of the malignant class).
5. Training/validation curves, overfitting check, early stopping for the Neural Network (epoch with the lowest validation loss).
6. Final evaluation on the test set: Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrices, ROC curves, model comparison.

## Results on the test set (malignant = positive class)
| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Decision Tree | 0.9070 | 0.9286 | 0.8125 | 0.8667 | 0.9086 |
| Random Forest | 0.8837 | 0.8667 | 0.8125 | 0.8387 | 0.9826 |
| Neural Network | 0.9651 | 0.9677 | 0.9375 | 0.9524 | 0.9907 |

The Neural Network was the best model in our experiment. The validation and test sets are small (85 and 86 samples), so small differences between models should be read carefully.

## Libraries
Python 3, pandas, numpy, matplotlib, seaborn, scikit-learn.

> Student project for learning purposes. It is not a medical tool.
