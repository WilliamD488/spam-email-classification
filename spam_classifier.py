import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# Load Dataset

df = pd.read_csv("emails.csv")

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSummary Statistics:")
print(df.describe())

# Exploratory Data Analysis (EDA)

# Spam vs Non-Spam Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Prediction", data=df)
plt.title("Spam vs Non-Spam Emails")
plt.xlabel("Prediction (0 = Not Spam, 1 = Spam)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("spam_distribution.png", dpi=300)
plt.show()

# Prepare Data

X = df.drop(columns=["Email No.", "Prediction"])
y = df["Prediction"]

print("\nFeature Matrix Shape:", X.shape)
print("Target Shape:", y.shape)


# Top 20 Most Frequent Words (excluding words shorter than 3 characters)

word_counts = X.sum()

# Remove short words
word_counts = word_counts[word_counts.index.str.len() >= 3]

# Get top 20
word_counts = word_counts.sort_values(ascending=False).head(20)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=word_counts.index,
    y=word_counts.values
)

plt.xticks(rotation=45, ha="right")
plt.title("Top 20 Most Frequent Words")
plt.xlabel("Word")
plt.ylabel("Total Frequency Across Emails")
plt.tight_layout()
plt.savefig("top20_words.png", dpi=300)
plt.show()

# Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train Models

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# Support Vector Machine
svm = SVC()
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)

# Multinomial Naive Bayes
nb = MultinomialNB()
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_test)

# Model Evaluation

print("\n")
print("=" * 60)
print("MODEL RESULTS")
print("=" * 60)

models = {
    "Logistic Regression": lr_pred,
    "Decision Tree": dt_pred,
    "Random Forest": rf_pred,
    "Support Vector Machine": svm_pred,
    "Multinomial Naive Bayes": nb_pred
}

results = []

for name, prediction in models.items():

    accuracy = accuracy_score(y_test, prediction)

    results.append([name, accuracy])

    print("\n")
    print(name)
    print("-" * 40)

    print("Accuracy:", accuracy)

    print("\nClassification Report:")
    print(classification_report(y_test, prediction))

# Results Table

results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy"]
)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n")
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results_df)

results_df.to_csv(
    "model_results.csv",
    index=False
)

# Confusion Matrix (Random Forest)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    rf_pred
)

plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

# Feature Importance

importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
)

top20 = importance.sort_values(
    ascending=False
).head(20)

plt.figure(figsize=(10,6))

sns.barplot(
    x=top20.values,
    y=top20.index
)

plt.title("Top 20 Most Important Features")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()

# 5-Fold Cross Validation

scores = cross_val_score(
    rf,
    X,
    y,
    cv=5
)

print("\n")
print("=" * 60)
print("5-FOLD CROSS VALIDATION")
print("=" * 60)

print("Scores:", scores)
print("Average Accuracy:", scores.mean())

print("\nFinished Successfully!")


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print(classification_report(y_test, rf_pred))
