# Credit Card Fraud Detection System

## Project Overview
A machine learning-based fraud detection system that identifies potentially fraudulent credit card transactions. The project uses a Random Forest classifier to distinguish between legitimate and fraudulent transactions and provides an interactive Streamlit dashboard for real-time single-transaction analysis and batch CSV predictions.

## Objectives
- Detect fraudulent credit card transactions.
- Handle highly imbalanced transaction data.
- Compare multiple machine learning algorithms.
- Analyze important features influencing fraud predictions.
- Build an interactive dashboard for transaction analysis.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Imbalanced-learn
- Matplotlib and Plotly
- Streamlit
- Joblib
- Jupyter Notebook

## Machine Learning Models
The following algorithms were explored:
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- Isolation Forest

**Final Model:** Tuned Random Forest Classifier.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 99.95% |
| Precision | 93.24% |
| Recall | 72.63% |
| F1-Score | 81.66% |
| PR-AUC | 80.73% |

*Note: These are the recorded evaluation results from the project experiments. Recall is below the initial 90% target.*

## Dashboard Features
- Overview of transaction analysis.
- Batch fraud detection through CSV upload.
- Single transaction fraud prediction.
- Fraud probability scores.
- Model performance and feature importance visualizations.
- Downloadable prediction results.

## Project Structure
```text
PR-1/
├── app/
│   └── app.py
├── dataset/
│   └── creditcard.csv
├── models/
│   └── fraud_detection_model.pkl
├── notebooks/
│   └── fraud_detection.ipynb
├── feature_importance.csv
├── requirements.txt
└── README.md
```

## Installation and Setup

1. Clone the repository:
```bash
git clone https://github.com/atharvasurwase10-star/Credit-Card-Fraud-Detection
```

2. Navigate to the project folder:
```bash
cd PR-1
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:
```bash
streamlit run app/app.py
```

## Dataset
The project uses the Credit Card Fraud Detection dataset from Kaggle.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Future Improvements
- Improve fraud recall while maintaining high precision.
- Explore advanced anomaly detection techniques.
- Implement real-time transaction data integration.
- Optimize prediction latency for production deployment.

## Author
Atharva Surwase
Developed as part of a Machine Learning Internship project at Vaidsys Technologies.
