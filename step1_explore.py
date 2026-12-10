import pandas as pd

# 1. Folder mein rakhi CSV file direct load karna
df = pd.read_csv("Titanic-Dataset.csv")

# 2. Basic info, columns, data types aur missing values check karna
print("Dataset Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types & Non-Null Counts:")
print(df.info())

print("\nMissing (Null) Values per column:")
print(df.isnull().sum())