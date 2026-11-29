# Credit Card Default Prediction – End-to-End Machine Learning Project

## Project Overview
This project uses Machine Learning classification algorithms to predict whether a credit card customer is likely to default on their payment next month.

The project follows an end-to-end Machine Learning workflow, from data preprocessing and exploratory data analysis to model building, optimization, and deployment using Streamlit.

## Project Objectives
- Understand customer payment and credit information.
- Perform data cleaning and preprocessing.
- Explore patterns in customer default behaviour.
- Train and compare multiple classification algorithms.
- Optimize the best-performing model.
- Deploy the final prediction pipeline as a web application.

## Dataset
- Dataset: Credit Card Defaulter Prediction
- Total records: 30,000
- Original columns: 25
- Target variable: Default payment next month
- Classification type: Binary classification

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Project Workflow

### Sprint 1 – Data Understanding and Preprocessing
- Dataset inspection
- Data cleaning
- Duplicate and missing-value checks
- Categorical encoding
- Exploratory Data Analysis

### Sprint 2 – Model Building and Evaluation
Trained and evaluated:
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine
- Naive Bayes

### Sprint 3 – Optimization and Final Model
- Hyperparameter tuning using GridSearchCV
- Random Forest optimization
- Feature importance analysis
- Model evaluation

**Optimized Random Forest Results:**

| Metric | Score |
|---|---:|
| Accuracy | 77.75% |
| Precision | 49.75% |
| Recall | 59.16% |
| F1 Score | 54.04% |

### Sprint 4 – Deployment and MLOps
- Built a complete prediction pipeline.
- Saved trained models and preprocessing components.
- Validated pipeline predictions against the original model.
- Achieved 100% prediction agreement on 6,000 test records.
- Deployed the application using Streamlit Community Cloud.

## Live Application
[Credit Card Default Prediction – Streamlit App](https://creditcarddefaultprediction-fv9cptsby9uukcm8cut7ao.streamlit.app/)

## GitHub Repository
[Credit Card Default Prediction – GitHub](https://github.com/ammupridani/Credit_Card_Default_Prediction)

## Run the Project Locally

1. Clone the repository:

```bash
git clone https://github.com/ammupridani/Credit_Card_Default_Prediction.git
```

2. Navigate to the project folder:

```bash
cd Credit_Card_Default_Prediction
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app/app.py
```

## Project Structure

```text
Credit_Card_Default_Prediction/
│
├── app/
│   └── app.py
├── data/
├── model/
├── reports/
├── src/
├── requirements.txt
└── README.md
```

## Conclusion
This project demonstrates an end-to-end Machine Learning classification workflow for predicting credit card payment defaults, including data preprocessing, model evaluation, hyperparameter optimization, pipeline validation, and web application deployment.
