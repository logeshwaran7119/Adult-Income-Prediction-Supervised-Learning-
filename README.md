# Adult-Income-Prediction-Supervised-Learning-
🧠 Adult Income Prediction using Machine Learning

Predict whether a person earns >50K or ≤50K annually using supervised machine learning techniques.

📌 Project Overview

This project aims to build a predictive model that determines whether an individual's income exceeds 50K based on demographic and work-related attributes.
The workflow includes:

Data Cleaning & Preprocessing

Exploratory Data Analysis (EDA)

Feature Engineering

Training Multiple ML Models

Model Comparison

Deployment using Streamlit

The best-performing model is saved and deployed for real-time predictions.

📂 Dataset Information

Dataset Name: Adult Income Dataset

Source: UCI Machine Learning Repository

Target Variable: income (<=50K, >50K)

Key Features

Age

Education

Occupation

Marital Status

Gender

Hours-per-week

Capital-gain / Capital-loss

Workclass, etc.

🎯 Problem Statement

The goal is to accurately predict whether a person earns more than 50K using personal, demographic, and employment-related details.
Machine Learning helps identify important factors influencing income and automates predictions for better decision-making.

🔁 Project Workflow
1️⃣ Data Collection

Loaded dataset using Pandas

Verified structure & quality

2️⃣ Data Cleaning

Removed unnecessary columns

Handled missing values (e.g., “?” cleaned)

Converted categorical values to numbers

Scaled numerical features

3️⃣ EDA (Exploratory Data Analysis)

Univariate, Bivariate, and Multivariate analysis

Distribution plots, boxplots, countplots, heatmaps

Identified major income-influencing factors

4️⃣ Data Preprocessing

Label Encoding (Income, Gender)

One-Hot Encoding for multi-categorical columns

Feature Scaling using StandardScaler

Train-test split (80% train / 20% test)

5️⃣ Model Training

Trained multiple ML models:

Logistic Regression

SVM

KNN

Decision Tree

Random Forest

XGBoost

6️⃣ Model Evaluation

Evaluated using:

Accuracy Score

Precision

Recall

F1-score

📊 Best Model

XGBoost delivered the highest accuracy among all models.

🚀 Model Deployment

Saved the best model using Joblib

Built an interactive Streamlit web app

Users can input details and get instant income predictions

📈 Results & Insights

Key factors influencing income:

Age

Education Level

Occupation

Hours-per-week

Capital Gain

Marital Status

Machine Learning models provided strong predictive results.

🏁 Conclusion

Successfully built a system to classify income groups

Cleaned & prepared data for ML

Tested multiple models and selected the best one

Deployed the model for real-world use

ML proved effective for pattern detection & automated predictions

📎 Technologies Used

Python

Pandas, NumPy

Scikit-learn

XGBoost

Matplotlib / Seaborn

Streamlit

Joblib

📁 Project Structure
📦 Adult-Income-Prediction
 ┣ 📂 Dataset
 ┣ 📂 Notebooks
 ┣ 📂 Models
 ┣ 📂 Streamlit-App
 ┣ 📜 README.md
 ┣ 📜 requirements.txt
 ┗ 📜 app.py

▶️ How to Run the Project
1. Clone the repository
git clone https://github.com/yourusername/adult-income-prediction.git

2. Install dependencies
pip install -r requirements.txt

3. Run Streamlit app
streamlit run app.py
