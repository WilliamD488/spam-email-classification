# Spam Email Classification

A machine learning project that compares five classification algorithms to detect spam emails using Python and Scikit-learn.

## Overview

Spam emails are a common form of unwanted communication that can expose users to scams, phishing attempts, and malicious content. This project explores how machine learning can distinguish spam emails from legitimate emails using word-frequency data.

The goal of this project was to train, evaluate, and compare multiple classification algorithms to determine which model performs best at identifying spam emails.

## Dataset

The dataset was obtained from Kaggle:

**[Email Spam Classification Dataset CSV](https://www.kaggle.com/datasets/balaka18/email-spam-classification-dataset-csv)**

Dataset details:

- **5,172 email records**
- **3,000 word-frequency features**
- **1 target variable:** `Prediction`

Each feature represents the frequency of a particular word in an email.

The target variable is encoded as:

- `0` — Not Spam
- `1` — Spam

The `Email No.` column was removed because it is an identifier and does not provide meaningful predictive information.

## Exploratory Data Analysis

Before training the models, I explored the dataset to better understand its structure, word frequencies, and distribution of spam and non-spam emails.

### Spam vs. Non-Spam Distribution

Visualizes the distribution of spam and legitimate emails in the dataset.

<img width="1800" height="1200" alt="spam_distribution" src="https://github.com/user-attachments/assets/80f1eb2d-e0e5-4bf6-b265-d2650fc0205e" />


### Top 20 Most Frequent Words

Displays the 20 most frequent words across the dataset based on their total word-frequency counts.

<img width="3600" height="1800" alt="top20_words" src="https://github.com/user-attachments/assets/50c39b6a-bddc-4645-b661-e4630fb99397" />

## Machine Learning Models

Five classification algorithms were trained and compared:

| Model | Description |
|---|---|
| Logistic Regression | Linear model used for binary classification |
| Decision Tree | Tree-based model that makes predictions using feature-based decisions |
| Random Forest | Ensemble learning algorithm that combines multiple decision trees |
| Support Vector Machine (SVM) | Classifier that identifies decision boundaries between classes |
| Multinomial Naive Bayes | Probabilistic classifier commonly used for text classification |

## Methodology

The project follows a standard machine learning workflow:

1. **Data Loading:** Imported the dataset using Pandas.
2. **Data Exploration:** Examined dataset dimensions, column names, data types, missing values, and summary statistics.
3. **Data Preparation:** Removed the email identifier column and separated the input features from the target variable.
4. **Train-Test Split:** Divided the dataset into 80% training data and 20% testing data using stratified sampling and a random state of 42.
5. **Model Training:** Trained five classification algorithms using Scikit-learn.
6. **Model Evaluation:** Compared performance using accuracy, precision, recall, and F1-score.
7. **Cross-Validation:** Applied 5-fold cross-validation to evaluate Random Forest performance.
8. **Visualization:** Generated data distribution charts, feature importance plots, and confusion matrices to analyze results.

## Model Evaluation

Each model was evaluated using predictions on the held-out test dataset.

Evaluation metrics included:

- **Accuracy:** Percentage of total predictions that were correct.
- **Precision:** Percentage of predicted spam emails that were actually spam.
- **Recall:** Percentage of actual spam emails correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.

### Best-Performing Model: Logistic Regression

Logistic Regression achieved the strongest overall performance in the reported results.

| Metric | Result |
|---|---:|
| Accuracy | 98.26% |
| F1-Score | 0.97 |

The script also generates a `model_results.csv` file containing the accuracy comparison of all five classification models.

### Random Forest: Feature Importance

The Random Forest model's `feature_importances_` attribute was used to identify the 20 most important word-frequency features contributing to its predictions.

<img width="3000" height="1800" alt="feature_importance" src="https://github.com/user-attachments/assets/d25c043c-fb4f-43a1-9634-041c4984275f" />

### Random Forest: Confusion Matrix

The confusion matrix compares the Random Forest model's predictions against the actual labels, showing correctly and incorrectly classified spam and non-spam emails.

<img width="1920" height="1440" alt="confusion_matrix" src="https://github.com/user-attachments/assets/ee7b86d2-dcba-4695-b217-8ab57957636a" />

## Project Report

For a more detailed explanation of the project, methodology, 
model comparisons, and findings, see the full report below.

[DANG_report2.pdf](https://github.com/user-attachments/files/35771778/DANG_report2.pdf)


## Technologies Used

- **Python** — Primary programming language
- **Pandas** — Data loading, manipulation, and analysis
- **Matplotlib** — Data visualization
- **Seaborn** — Statistical visualization
- **Scikit-learn** — Machine learning, model training, cross-validation, and evaluation

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/WilliamD488/spam-email-classification.git
cd spam-email-classification
```

### 2. Install Dependencies

```bash
pip install pandas matplotlib seaborn scikit-learn
```

### 3. Download the Dataset

Download the [Email Spam Classification Dataset from Kaggle](https://www.kaggle.com/datasets/balaka18/email-spam-classification-dataset-csv).

Place the downloaded `emails.csv` file in the root project directory, alongside `spam_classifier.py`.

### 4. Run the Python Script

```bash
python spam_classifier.py
```

The script will:

- Load and explore the email dataset.
- Train five machine learning classification models.
- Print classification reports and model accuracy.
- Generate a model comparison CSV file.
- Perform 5-fold cross-validation on the Random Forest model.
- Generate four data visualization images.

## Project Structure

```text
spam-email-classification/
│
├── spam_classifier.py           # Main Python script
├── README.md                    # Project documentation
├── .gitignore                   # Files excluded from Git
├── Dang_report2.pdf             # Detailed project report
│
├── spam_distribution.png        # Spam vs. non-spam distribution
├── top20_words.png              # Top 20 most frequent words
├── feature_importance.png       # Random Forest feature importance
├── confusion_matrix.png         # Random Forest confusion matrix
│
└── model_results.csv            # Model comparison results
```

**Note:** The original `emails.csv` dataset is not included in the repository. Download it from the Kaggle dataset linked above and place it in the project directory before running the script.

**Note:** `emails.csv` is downloaded separately from Kaggle and is not included in the repository.

## Key Takeaways

Through this project, I gained practical experience with:

- Exploring and preparing a real-world classification dataset.
- Training and comparing multiple machine learning algorithms.
- Evaluating classification models using accuracy, precision, recall, and F1-score.
- Applying cross-validation to assess model performance.
- Analyzing feature importance to understand which inputs influence model predictions.
- Visualizing classification results using confusion matrices.

## Future Improvements

- Implement a feature that accepts new email text and predicts whether it is spam.
- Experiment with natural language processing techniques such as TF-IDF.
- Explore additional classification algorithms and hyperparameter tuning.
- Investigate methods to improve model generalization on unseen email data.

## Acknowledgments

Dataset provided by [Balaka18 on Kaggle](https://www.kaggle.com/datasets/balaka18/email-spam-classification-dataset-csv).
