
# Online Shopping Purchase Predictor

A machine learning project that analyzes online shopping visitor sessions and predicts whether a visitor is likely to make a purchase.

The project uses the **Online Shoppers Purchasing Intention Dataset**, applies exploratory data analysis and data preprocessing, compares multiple classification algorithms, and deploys a Random Forest model through an interactive Streamlit application.

## Live Application

**Try the application:** http://online-shopping-purchase-predictor.streamlit.app/

## Project Overview

Online shopping websites receive visitors with different browsing patterns and purchase intentions. Understanding these patterns can help businesses identify sessions that are more likely to result in a purchase.

The objective of this project is to develop a classification model that estimates the likelihood of a purchase based on visitor session information.

Users can enter session details into the Streamlit application and receive:
- Estimated purchase probability.
- Purchase Likely or Purchase Not Likely classification.
- An explanation of the prediction and classification threshold.

## Dataset

**Dataset:** Online Shoppers Purchasing Intention Dataset

**Source:** UCI Machine Learning Repository

- Original records: 12,330
- Original features: 17 input features and 1 target variable
- Records after duplicate removal: 12,205
- Target variable: `Revenue`

The dataset contains information about visitor browsing activity, page durations, bounce rates, exit rates, visitor type, website traffic, and other session characteristics.

The target variable indicates whether a shopping session resulted in a purchase.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Project Workflow

### 1. Data Understanding and Cleaning

- Inspected dataset dimensions, column names, data types and statistical summaries.
- Checked for missing values and duplicate records.
- Identified 125 duplicate rows.
- Removed duplicate records, resulting in 12,205 observations.
- Examined the distribution of the target variable.

### 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand visitor behaviour and identify patterns in the dataset.

Analysis included:
- Numerical feature distributions.
- Outlier inspection using boxplots.
- Categorical feature distributions.
- Correlation analysis.
- Purchase behaviour across visitor types, months and weekends.
- Comparison of browsing activity between purchasing and non-purchasing sessions.

### EDA Visualizations

**Revenue Distribution**

![Revenue Distribution](assets/01_revenue_distribution.png)

**Feature Correlation Heatmap**

![Correlation Heatmap](assets/correlation_heatmap.png)

### 3. Feature Selection and Preprocessing

- Selected 16 input features for model development.
- Excluded `Revenue` as the target variable.
- Excluded `PageValues` from the model input features.
- Split the dataset into training (80%) and testing (20%) sets using stratified sampling.
- Applied numerical preprocessing and one-hot encoding for categorical variables through Scikit-learn pipelines.

### 4. Model Development and Comparison

Evaluated multiple classification algorithms, including:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Support Vector Machine (SVM)

Random Forest was selected for the final model based on the model comparison and threshold evaluation.

### 5. Classification Threshold Selection

The dataset has an imbalanced target distribution, with fewer purchase sessions than non-purchase sessions.

To evaluate the effect of different classification thresholds, a separate validation dataset was created from the training data.

Several thresholds were tested using precision, recall and F1-score.

A **20% classification threshold** was selected for the final Random Forest model.

The threshold determines how predicted probabilities are converted into classification labels:

- Probability greater than or equal to 20%: Purchase Likely
- Probability below 20%: Purchase Not Likely

The final model was trained on the complete training dataset and evaluated on the held-out test dataset.

## Model Evaluation

### Model Evaluation Results

![Model Evaluation](assets/model_evaluation.png)

The final Random Forest model was evaluated using the following metrics:

| Metric | Test Result |
|---|---:|
| Accuracy | 70.71% |
| Precision | 30.20% |
| Recall | 66.49% |
| F1-score | 41.54% |
| ROC-AUC | 77.29% |

### Confusion Matrix

| | Predicted: No Purchase | Predicted: Purchase |
|---|---:|---:|
| Actual: No Purchase | 1,472 | 587 |
| Actual: Purchase | 128 | 254 |

The model identified 254 actual purchase sessions out of 382 in the test dataset.

The selected threshold provides a balance between identifying purchase sessions and limiting false-positive predictions. However, the precision indicates that a considerable number of sessions classified as likely to purchase did not result in purchases.

## Streamlit Application

### Application Preview

![Application Homepage](assets/app_homepage.png)

### Purchase Prediction Result

![Prediction Result](assets/prediction_result.png)


The trained Random Forest pipeline is integrated into an interactive Streamlit application.

The application allows users to enter:

- Browsing activity.
- Time spent on different website pages.
- Session behaviour.
- Visitor and website information.
- Additional technical session details.

It then displays the estimated purchase probability and the corresponding classification.

**Live Demo:** http://online-shopping-purchase-predictor.streamlit.app/

online-shopping-purchase-predictor/
│
├── .devcontainer/
│   └── devcontainer.json
│
├── assets/
│   ├── hero_banner.png
│   └── profile.jpg
│
├── data/
│   └── online_shoppers_intention.csv
│
├── eda_outputs/
│   ├── 01_revenue_distribution.png
│   ├── correlation_heatmap.png
│   └── ... other EDA visualizations
│
├── JNotebook/
│   ├── final_online_shoppers_model.pkl
│   └── online_shoppers_eda.ipynb
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md

## Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/SriSai-karthik/online-shopping-purchase-predictor.git
```

### 2. Navigate to the project directory

```bash
cd online-shopping-purchase-predictor
```

### 3. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## Limitations

- The model is trained on historical dataset observations and may not represent all real-world shopping environments.
- The dataset contains an imbalanced target variable.
- The selected classification threshold affects the number of sessions classified as likely to purchase.
- The estimated probability is not a guarantee of an actual purchase.
- The model's performance may differ when applied to new datasets or different website environments.

## Disclaimer

This project is developed for educational and portfolio purposes. Predictions are machine learning estimates based on historical data and should not be treated as guaranteed outcomes or used as the sole basis for business decisions.

## Author

**Sridhara Sri Sai Karthik**

Machine Learning and Data Analytics Portfolio Project
