# Drug-Induced Autoimmunity Prediction with Ensemble Machine Learning

Reproduction and extension of the **InterDIA** framework, which predicts whether a drug compound is likely to trigger Drug-Induced Autoimmunity (DIA) using molecular descriptors.

## Problem

Drug-Induced Autoimmunity is a serious adverse reaction where the immune system attacks the body in response to a drug. Detecting this risk early in drug development is expensive and slow using lab testing. This project uses machine learning on molecular descriptor data (RDKit) to predict DIA risk directly from a compound's chemical structure — and the dataset is heavily imbalanced, which makes it a good test of resampling and ensemble techniques.

## Approach

- **Feature engineering:** variance thresholding, correlation filtering, mutual information, embedded tree-based selection, recursive feature elimination (RFECV), and genetic algorithm-based selection
- **Class imbalance handling:** SMOTE-Tomek resampling
- **Models:** Balanced Random Forest, Easy Ensemble Classifier, and Balanced Bagging with XGBoost/LightGBM/GBDT
- **Proposed model:** a stacking ensemble (XGBoost + LightGBM + Random Forest, with a logistic regression meta-learner) on top of L1-regularized feature selection
- **Evaluation:** 10-fold stratified cross-validation, out-of-fold predictions, and external validation — using accuracy, sensitivity, specificity, MCC, and AUC (appropriate metrics for imbalanced classification, where accuracy alone is misleading)

## Results

| Metric | Result |
|---|---|
| 10-Fold CV AUC | 0.9957 |
| Out-of-Fold AUC | 0.9896 |
| External Validation Accuracy | 0.9250 |
| External Validation AUC | 1.0000 |

The reproduced results closely matched the original InterDIA paper's findings, and the proposed stacking ensemble was evaluated against the reproduced baseline models.

## Tools

`Python` · `scikit-learn` · `XGBoost` · `LightGBM` · `imbalanced-learn` · `pandas` · `matplotlib` / `seaborn`

## What I'd improve next

- Test the proposed model on an independent external dataset beyond the paper's original test set
- Explore SHAP values for feature-level interpretability of the stacking model
