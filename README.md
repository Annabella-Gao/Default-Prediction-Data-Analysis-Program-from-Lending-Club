**LendingClub Credit Risk Modeling**

This project analyzes LendingClub loan data from a conservative investor’s perspective.
Our goal is to build a machine learning model that can identify risky loans while controlling for false positives (i.e., avoid rejecting too many good borrowers).

**📌 Objectives**

Construct a classifier that achieves:

（1）True Positive Rate (TPR) ≥ 50%

（2）False Positive Rate (FPR) < 7%

（3）Provide interpretable visualizations of important financial features.

（4）Deliver a reproducible Python workflow with clear outputs.

**🛠️ Methods**

（1）Data Preparation

Input dataset: Data/filtered_loans.xlsx (pre-processed LendingClub loans).

Target: loan_status (1 = default/bad, 0 = paid/good).

One-hot encoded categorical variables already included.

（2）Modeling

Compared Logistic Regression (with class balancing) and HistGradientBoosting.

Selected the model with better validation AUC.

Applied threshold search to meet TPR/FPR constraints.

（3）Evaluation

Saved ROC curve with selected operating point.

Generated confusion matrix and summary report.

Produced distributions of top features (e.g., interest rate, FICO, DTI) by loan outcome.


**🚀 Contributions**

Implemented balanced model training for imbalanced credit risk data.

Designed a threshold selection algorithm to satisfy investor-oriented constraints.

Automated generation of evaluation reports and plots for transparency.

Ensured reproducibility with a single Python script and clear folder structure.
