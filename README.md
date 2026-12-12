# Multi-Model Ensemble for Noisy Data Classification

**Student:** 24F-AI-098
**Course:** Machine Learning (ML Complex Computing Activity)
**Dataset:** Titanic Survival (891 passengers, `data/titanic.csv`)

## Overview

This project builds a machine learning pipeline for a noisy real-world dataset. It covers preprocessing of missing values, outliers, and irrelevant features; training and comparing Decision Tree, Naive Bayes, and Support Vector Machine models; applying ensemble methods (Bagging, Boosting, and soft voting); and analyzing overfitting with pruning and regularization.

## Results

Cross-validated performance (5-fold stratified CV, mean over folds):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree (unpruned) | 0.790 | 0.730 | 0.722 | 0.725 | 0.779 |
| Decision Tree (pruned) | 0.823 | 0.802 | 0.716 | 0.756 | 0.856 |
| Naive Bayes | 0.813 | 0.752 | 0.766 | 0.758 | 0.854 |
| SVM (RBF) | 0.833 | 0.817 | 0.728 | 0.769 | 0.850 |
| Bagging (200 trees) | 0.824 | 0.780 | 0.757 | 0.767 | 0.874 |
| AdaBoost (depth 2) | 0.828 | 0.793 | 0.748 | 0.770 | 0.881 |
| Gradient Boosting | 0.850 | 0.841 | 0.751 | 0.793 | 0.887 |
| Soft Voting (DT+NB+SVM) | 0.829 | 0.800 | 0.742 | 0.769 | 0.866 |

Gradient Boosting performed best overall. Pruning removed most of the overfitting seen in the unpruned decision tree.

## Repository Structure

```
.
├── README.md
├── data/
│   └── titanic.csv                       # Dataset used by the notebook
├── notebook/
│   └── ensemble_noisy_classification.ipynb  # Full pipeline with comments and plots
├── report/
│   └── ensemble_report.docx              # 2-page project report
└── results/
    └── model_results.csv                 # Metrics for every model
```

## How to Run

1. Install Python 3.10 or newer.
2. Install the dependencies:
   ```
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
3. Start Jupyter from the repository root:
   ```
   jupyter notebook
   ```
4. Open `notebook/ensemble_noisy_classification.ipynb`.
5. No path changes are needed. The notebook looks for the data in its own folder first, then in `../data/`.
6. Choose **Kernel > Restart & Run All**.

## Methodology Summary

- **Preprocessing:** feature engineering (Title, FamilySize, IsAlone), median and most-frequent imputation, IQR winsorizing on Age and Fare, scaling, and one-hot encoding. All steps run inside a scikit-learn Pipeline and are fit only on training folds to prevent data leakage.
- **Feature selection:** a random-forest importance check showed every feature contributes, so none were removed.
- **Overfitting:** a validation curve over tree depth guided the pruning choice (max_depth = 4, min_samples_leaf = 10, ccp_alpha = 0.005).
- **Ensembles:** Bagging, AdaBoost, Gradient Boosting, and soft voting across three base models.

## Notes

- The Bank Marketing dataset suggested in the assignment could not be downloaded in the development environment, so the Titanic dataset (also listed as an accepted option) was used.
- Differences between the top models are within about 1 to 2 points and no formal significance test was run.
