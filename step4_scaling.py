import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Step 3 ki saved file load karna
try:
    df = pd.read_csv("step3_encoded.csv")
except FileNotFoundError:
    df = pd.read_csv("Titanic-Dataset.csv")
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df["Sex"] = df["Sex"].map({"male": 1, "female": 0})
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)

num_cols = ["Age", "Fare"]

print("Before scaling (Mean & Std):")
print(df[num_cols].agg(["mean", "std"]))

# 1. Standardization (mean = 0, std = 1)
scaler_std = StandardScaler()
df_standardized = df.copy()
df_standardized[num_cols] = scaler_std.fit_transform(df[num_cols])

print("\nAfter Standardization (Mean & Std):")
print(df_standardized[num_cols].agg(["mean", "std"]).round(4))

# 2. Normalization (Min-Max scaling between 0 and 1)
scaler_norm = MinMaxScaler()
df_normalized = df.copy()
df_normalized[num_cols] = scaler_norm.fit_transform(df[num_cols])

print("\nAfter Normalization (Min & Max):")
print(df_normalized[num_cols].agg(["min", "max"]).round(4))

# Save scaled dataset (standardized version as next step input)
df_standardized.to_csv("step4_scaled.csv", index=False)
print("\nSaved 'step4_scaled.csv' successfully!")