# Loan Default Risk Classifier

An end-to-end machine learning project for predicting loan default risk.

## Objectives

- Perform exploratory data analysis
- Clean and preprocess real-world financial data
- Handle class imbalance
- Apply SMOTE
- Compare multiple classification algorithms
- Tune the best-performing model
- Evaluate using precision, recall, F1-score, ROC-AUC and PR-AUC
- Build a reusable Scikit-learn pipeline
- Save the final trained model

## Project Structure

- data/ — raw and processed datasets
- 
otebooks/ — analysis and experimentation
- src/ — reusable Python modules
- models/ — trained models
- eports/ — evaluation reports
- igures/ — generated visualizations
- 	ests/ — unit tests
- config/ — model configuration

## Workflow

1. Data collection
2. Exploratory Data Analysis
3. Data preprocessing
4. Feature engineering
5. Class imbalance analysis
6. SMOTE
7. Model comparison
8. Hyperparameter tuning
9. Final evaluation
10. Model serialization

## Evaluation Metrics

Because loan default is generally an imbalanced classification problem, accuracy alone is not sufficient.

Primary metrics:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

## Technologies

Python, Pandas, NumPy, Scikit-learn, Imbalanced-learn, XGBoost, Matplotlib, Seaborn, Jupyter, Git and GitHub.
