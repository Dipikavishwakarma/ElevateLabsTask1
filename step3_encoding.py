import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Step 2 ki saved file load karna (agar na ho to Titanic-Dataset.csv se fallback)
try:
    df = pd.read_csv("step2_no_missing.csv")
except FileNotFoundError:
    df = pd.read_csv("Titanic-Dataset.csv")
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

print("Before encoding - Sex & Embarked sample:")
print(df[["Sex", "Embarked"]].head())

# 1. Label Encoding on 'Sex'
le = LabelEncoder()
df["Sex"] = le.fit_transform(df["Sex"])

# 2. One-Hot Encoding on 'Embarked'
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)

print("\nAfter encoding - Columns & sample:")
embarked_cols = [c for c in df.columns if c.startswith("Embarked_")]
print(df[["Sex"] + embarked_cols].head())

# Save encoded dataset
df.to_csv("step3_encoded.csv", index=False)
print("\nSaved 'step3_encoded.csv' successfully!")