# Diabetes Prediction from Noisy Medical Data

Machine Learning – Complex Computing Problem (CLO 2) | Individual assignment

## Author

**Hassan Zahid Hashmi** – Roll No: 24F-AI-045

## About the Project

This project predicts whether a patient has diabetes from 8 medical measurements (Pima Indians Diabetes dataset, 768 patients). The data is noisy: many impossible zero values stand in for missing measurements, there are outliers, and some features carry little information. The project cleans the data, compares a Decision Tree, Naive Bayes and an SVM, improves them with Bagging and AdaBoost, and tests how each model behaves when more noise is added.

## What I Did

1. **Preprocessing:** turned impossible zeros (glucose, blood pressure, skin thickness, insulin, BMI) into missing values, filled them with the median, clipped outliers (1.5 x IQR), standardized the features and kept the 6 best ones (F-test). All steps are inside a scikit-learn `Pipeline`, so there is no data leakage.
2. **Models:** Decision Tree, Naive Bayes and SVM (RBF), evaluated with 5-fold stratified cross-validation and tuned with `GridSearchCV` (scoring: F1, because only 35% of patients are diabetic).
3. **Ensembles:** Bagging (decision trees) and AdaBoost.
4. **Evaluation:** accuracy, precision, recall and F1-score, plus confusion matrices.
5. **Overfitting:** unpruned vs. pruned tree, with a depth-vs-accuracy plot.
6. **Noise experiment:** Gaussian noise (0 to 1 standard deviation) added to the training features, averaged over 5 random draws, tested on clean data.

## Results (hold-out test set, 25%)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Tree (unpruned) | 0.708 | 0.585 | 0.567 | 0.576 |
| Tree (pruned) | 0.755 | 0.611 | 0.821 | 0.701 |
| Naive Bayes | 0.760 | 0.657 | 0.657 | 0.657 |
| SVM (RBF) | 0.760 | 0.627 | 0.776 | 0.693 |
| Bagging (trees) | 0.792 | 0.685 | 0.746 | 0.714 |
| AdaBoost (trees) | 0.776 | 0.731 | 0.567 | 0.639 |

The test set is small (192 patients), so cross-validation is the more reliable comparison; the notebook shows both.

## Key Findings

- The unpruned tree overfits: 1.00 training accuracy vs. 0.66 validation. Pruning cuts the gap from 0.34 to about 0.08.
- The tuned SVM is the most balanced model; the ensembles are not clearly better than it. Bagging is clearly better than a single unpruned tree.
- With extra noise, Bagging stays the best or tied for best (F1 0.714 to 0.666), while AdaBoost follows the noise more (0.639 to 0.576), because boosting keeps focusing on examples that stay wrong.

## Files

| File | Description |
|---|---|
| `Diabetes_Ensemble_Noisy_Data.ipynb` | Jupyter Notebook with code, comments, plots and results |
| `Diabetes_Assignment_Report.docx` | Short report (2 pages) |
| `diabetes.csv` | Dataset (Pima Indians Diabetes, 768 rows, with column names) |

## How to Run

1. Install Python 3 and the libraries:
   ```
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
2. Keep `diabetes.csv` in the same folder as the notebook (if it is missing, the notebook downloads the data).
3. Open `Diabetes_Ensemble_Noisy_Data.ipynb` in Jupyter or VS Code and choose **Run All**. It takes a few minutes.

Random seeds are fixed (`7`), so the results are reproducible.
