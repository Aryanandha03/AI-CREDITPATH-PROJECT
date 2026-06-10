import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score

# Load Dataset
df = pd.read_csv("data/Loan_default.csv")

# Remove LoanID
df = df.drop("LoanID", axis=1)

# Convert text columns to numbers
le = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

# X = Features
X = df.drop("Default", axis=1)

# y = Target
y = df["Default"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)


# Prediction
y_pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, y_pred)

print("Accuracy:", acc)

# ROC-AUC
y_prob = model.predict_proba(X_test)[:,1]

auc = roc_auc_score(y_test, y_prob)

print("ROC AUC Score:", auc)

import pickle

with open("model/loan_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model Saved Successfully")