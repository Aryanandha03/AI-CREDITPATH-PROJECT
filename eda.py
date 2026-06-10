import pandas as pd

df = pd.read_csv("data/Loan_default.csv")

print("Rows and Columns")
print(df.shape)

print("\nColumn Details")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())
print(df["Default"].value_counts())