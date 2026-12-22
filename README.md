# 🏦 Marketing Conversion Prioritizer

### Explainable Machine Learning for Bank Marketing Campaigns

An end-to-end Machine Learning project that predicts whether a customer is likely to subscribe to a bank term deposit. The application combines predictive analytics, model evaluation, Explainable AI (SHAP), and an interactive Streamlit dashboard.

**🚀 Live Demo:** [Open Marketing Conversion Prioritizer](https://marketing-conversion-prioritizer-bf2582tanvu5cuygcbb76i.streamlit.app/)

**📂 GitHub Repository:** [Marketing Conversion Prioritizer](https://github.com/shehab22osama-ux/Marketing-Conversion-Prioritizer)

**🤗 Model Repository:** [Hugging Face](https://huggingface.co/shehab3145/marketing-conversion-prioritizer)

---

## 1. Project Overview

Bank marketing campaigns require identifying customers who are more likely to subscribe to term deposits.

This project develops a binary classification system that predicts customer subscription outcomes using historical banking campaign data.

The system helps explore customer characteristics, estimate subscription outcomes, and understand the factors influencing model predictions.

### Main Objectives
- Analyze historical bank marketing data.
- Perform data cleaning and preprocessing.
- Build and compare three Machine Learning algorithms.
- Optimize model performance using hyperparameter tuning.
- Evaluate the selected model on unseen test data.
- Apply SHAP for global and local model explanations.
- Deploy an interactive application using Streamlit.

## 2. Dataset

**Dataset:** UCI Bank Marketing Dataset

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing)

The dataset contains historical direct marketing campaign records from a Portuguese banking institution.

- Target variable: `y`
- Classification type: Binary classification
- Target classes: `yes` and `no`
- Dataset size: 45,211 records

The `duration` feature was excluded from model training because it is only known after a customer interaction and could introduce data leakage.

## 3. Machine Learning Workflow

The project follows an end-to-end Machine Learning workflow:

1. Exploratory Data Analysis (EDA)
2. Data Cleaning and Preprocessing
3. Feature Engineering
4. Train-Test Splitting
5. Model Development
6. Cross-Validation
7. Hyperparameter Tuning
8. Model Evaluation
9. Explainable AI using SHAP
10. Streamlit Deployment

### Preprocessing
- Numerical missing-value imputation using the median.
- Categorical missing-value imputation using the most frequent value.
- One-Hot Encoding for categorical features.
- Standard Scaling for numerical features.
- Stratified train-test splitting.
- Preprocessing fitted within training pipelines to prevent data leakage.

## 4. Models Compared

Three classification algorithms were evaluated:

| Model | Description |
|---|---|
| Logistic Regression | Linear classification baseline |
| Decision Tree | Tree-based classification |
| Random Forest | Ensemble of decision trees |

Random Forest achieved the highest cross-validation F1-score after hyperparameter tuning.

## 5. Model Performance

### Tuned Model Comparison

| Model | Default F1 | Tuned F1 |
|---|---:|---:|
| Logistic Regression | 0.2749 | 0.3730 |
| Decision Tree | 0.3154 | 0.4118 |
| Random Forest | 0.3265 | **0.4692** |

### Final Test Results

The selected tuned Random Forest model achieved:

| Metric | Score |
|---|---:|
| Accuracy | 0.8573 |
| Precision | 0.4158 |
| Recall | 0.5416 |
| F1-Score | 0.4704 |
| ROC-AUC | 0.8005 |

The final test set was kept separate from model selection and hyperparameter tuning.

## 6. Explainable AI (SHAP)

SHAP (SHapley Additive exPlanations) was used to interpret model behavior.

### Global Explainability
Identifies the most influential features across customer predictions.

Important features included:
- Contact method
- Account balance
- Age
- Previous campaign outcome
- Housing loan status
- Campaign contact frequency

### Local Explainability
The application provides a SHAP Waterfall Plot explaining how individual customer features contribute to a prediction.

SHAP values describe model behavior and should not be interpreted as causal relationships.

## 7. Streamlit Application

The project includes an interactive web application with three main sections:

**Executive Overview**
- Historical campaign statistics.
- Target distribution.
- Dataset insights.

**Customer Prediction**
- Interactive customer information form.
- Yes/No prediction.
- Relative model scores.
- Individual SHAP explanation.

**Model & Data**
- Model architecture.
- Evaluation metrics.
- Responsible interpretation and limitations.

## 8. Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SHAP
- Joblib
- Streamlit

## 9. Project Structure

```text
Marketing-Conversion-Prioritizer/
│
├── app.py
├── requirements.txt
├── bank-full.csv
├── Marketing_Conversion_Prioritizer.ipynb
└── README.md
```

The trained model is hosted separately on Hugging Face and downloaded by the application when needed.

## 10. Run Locally

Clone the repository:

```bash
git clone https://github.com/shehab22osama-ux/Marketing-Conversion-Prioritizer.git
```

Navigate to the project directory:

```bash
cd Marketing-Conversion-Prioritizer
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 11. Deployment

The application is deployed using Streamlit Community Cloud.

- **Live Application:** https://marketing-conversion-prioritizer-bf2582tanvu5cuygcbb76i.streamlit.app/
- **Model Hosting:** Hugging Face Hub

## 12. Limitations

- The dataset represents historical campaign behavior and may not reflect current customer behavior.
- The target classes are imbalanced.
- Model scores are not guaranteed to be calibrated real-world probabilities.
- SHAP explanations describe learned model patterns, not causal effects.
- Predictions should support analysis rather than replace professional business judgment.

---

## Author

**Shehab Osama**

Computer Science Student | Machine Learning & Deep Learning

**Project:** Marketing Conversion Prioritizer

---

*Built as an end-to-end Machine Learning project combining predictive modeling, Explainable AI, and web application deployment.*
