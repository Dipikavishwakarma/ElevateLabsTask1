import pandas as pd
from sklearn.impute import SimpleImputer

# 1. Dataset load karna
df = pd.read_csv("Titanic-Dataset.csv")

print("Missing values BEFORE handling:")
print(df[["Age", "Embarked"]].isnull().sum())

# 2. Numerical column ('Age') -> Median se fill karna
num_imputer = SimpleImputer(strategy="median")
df[["Age"]] = num_imputer.fit_transform(df[["Age"]])

# 3. Categorical column ('Embarked') -> Most frequent (mode) se fill karna
cat_imputer = SimpleImputer(strategy="most_frequent")
df[["Embarked"]] = cat_imputer.fit_transform(df[["Embarked"]])

print("\nMissing values AFTER handling:")
print(df[["Age", "Embarked"]].isnull().sum())

# 4. Next step ke liye intermediate file save karna
df.to_csv("step2_no_missing.csv", index=False)
print("\nSaved 'step2_no_missing.csv' successfully!")