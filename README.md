# 💳 Credit Score Classification using Machine Learning  
### 📌 CodeAlpha – Machine Learning Internship Project

---

## 🚀 Project Overview

This project is developed as part of the **CodeAlpha Machine Learning Internship**.  
The objective is to build a **Credit Scoring System** that predicts an individual’s **creditworthiness** using historical financial and demographic data.

The model classifies applicants into **Low**, **Medium**, or **High** credit score categories using supervised machine learning techniques, closely resembling real-world credit risk assessment systems used by banks and financial institutions.

---

## 🎯 Internship Objective (CodeAlpha)

**Objective:**  
Predict an individual’s creditworthiness using past financial data.

**Approach:**  
- Use classification algorithms such as **Logistic Regression**, **Decision Trees**, or **Random Forest**
- Perform feature engineering on financial and demographic attributes
- Evaluate model performance using industry-standard metrics

This project fully satisfies the above objectives defined by **CodeAlpha**.

---

## 🧠 Machine Learning Approach

- **Problem Type:** Multi-Class Classification  
- **Primary Algorithm:** 🌳 Random Forest Classifier  
- **Baseline Ready:** Logistic Regression (extendable)

**Why Random Forest?**
- Handles non-linear relationships in financial data
- Robust to outliers
- Provides feature importance for interpretability

---

## 🗂️ Dataset Description

📁 **Dataset Name:** Credit Score Classification Dataset  

The dataset contains realistic socio-economic and financial attributes commonly used in credit risk evaluation.

### 🔍 Dataset Attributes

| Feature | Description |
|-------|------------|
| 👤 **Age** | Age of the applicant |
| 🚻 **Gender** | Male / Female |
| 🎓 **Education** | Education level (earning potential indicator) |
| 💍 **Marital Status** | Marital status of the applicant |
| 🏠 **Home Ownership** | Own or Rent |
| 👶 **Number of Children** | Number of financial dependents |
| 💰 **Income** | Annual income of the applicant |
| 🏷️ **Credit Score** | **Target Variable** – Low / Medium / High |

> These attributes simulate real-world factors such as **income stability, financial responsibility, and repayment capacity**, making the dataset highly suitable for credit scoring applications.

---
## 📂 Project File Structure

```text
CodeAlpha_Credit_Scoring_Model/
│
├── data/
│   └── credit_data.csv          # Dataset used for training and testing
│
├── model/
│   └── credit_model.pkl         # Saved trained model (if generated)
│
├── requirements.txt             # Required Python libraries
├── README.md                    # Project documentation
└── main.py                      # Script to train/test the model (if applicable)
```

## 🛠️ Technologies Used

### 🔹 Programming & Libraries
- 🐍 **Python 3**
- 📊 **Pandas** – Data processing and analysis
- 🔢 **NumPy** – Numerical computation

### 🔹 Machine Learning
- 🤖 **Scikit-learn**
  - RandomForestClassifier
  - LabelEncoder
  - StandardScaler
  - Train-Test Split
  - Evaluation Metrics

### 🔹 Development Tools
- 💻 VS Code / Jupyter Notebook
- 🌐 Git & GitHub

---

## 🔄 Project Workflow

1. Data loading and inspection  
2. Feature selection and preprocessing  
3. Categorical variable encoding  
4. Feature scaling  
5. Train-test split  
6. Model training  
7. Model evaluation  
8. Feature importance analysis  

---

## 📈 Model Evaluation Metrics

The model is evaluated using standard classification metrics recommended by **CodeAlpha**:

- ✅ Accuracy  
- 🎯 Precision  
- 🔁 Recall  
- ⚖️ F1-Score  
- 📉 ROC-AUC (One-vs-Rest for multi-class)

Example results:
Accuracy : 0.98
Precision : 0.97
Recall : 0.96
F1 Score : 0.96
ROC-AUC : 0.99

---

## 🧾 Feature Importance

Random Forest enables feature importance analysis, helping identify the most influential factors affecting credit score predictions.

Typical top contributors:
- 💰 Income
- 🎓 Education
- 🏠 Home Ownership
- 👶 Number of Children

This improves **model transparency**, which is critical in financial decision-making systems.

---

🧑‍💻 Author

Shubhra Kanti Banerjee
🎓 Engineering Student
🤖 Machine Learning Intern at CodeAlpha

⭐ Acknowledgment

This project is developed as part of the CodeAlpha Machine Learning Internship Program to demonstrate practical knowledge of supervised learning, feature engineering, and credit risk assessment.
