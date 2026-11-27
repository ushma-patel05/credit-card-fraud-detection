
# 💳 Credit Card Fraud Detection System

## Overview
A machine learning project that identifies potentially
fraudulent credit card transactions using classification
algorithms.

## Features
- Transaction data analysis and visualization
- Fraud detection using Logistic Regression
- Random Forest classification
- Class imbalance handling using class weights
- Model evaluation using Precision, Recall and F1-score
- Interactive Streamlit dashboard
- Transaction-level fraud prediction

## Technologies Used
Python, Pandas, NumPy, Scikit-learn,
Matplotlib, Seaborn, Streamlit, Joblib

## Machine Learning Models
1. Logistic Regression
2. Random Forest Classifier

## Dataset
Kaggle Credit Card Fraud Detection Dataset:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download creditcard.csv and place it inside the data folder.

## How to Run

Install dependencies:

pip install -r requirements.txt

Train the models:

python train_model.py

Launch dashboard:

streamlit run app.py

## Evaluation Metrics
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Disclaimer
This project is developed for educational
and demonstration purposes only.

## Dataset Setup

The dataset is not included in this repository
because of its large file size.

Download it from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

After downloading, extract creditcard.csv
and place it inside:

data/creditcard.csv