import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Step 4 ki file load karna (fallback agar pehle ke steps alag run kiye hon)
try:
    df = pd.read_csv("step4_scaled.csv")
    target_col = "Fare"
    # Note: step4_scaled.csv mein Fare standardized hai, isliye original scale ke liye
    # agar raw Fare chahiye ho to Titanic-Dataset.csv se bhi le sakte ho.
except FileNotFoundError:
    df = pd.read_csv("Titanic-Dataset.csv")
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    target_col = "Fare"

print("Rows BEFORE removing outliers:", len(df))

# 1. Boxplot BEFORE outlier removal
plt.figure(figsize=(8, 4))
sns.boxplot(x=df[target_col])
plt.title(f"{target_col} Boxplot Before Removing Outliers")
plt.tight_layout()
plt.savefig("fare_before_outliers.png")
plt.close()

# 2. IQR method se outliers detect aur remove karna
Q1 = df[target_col].quantile(0.25)
Q3 = df[target_col].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df_cleaned = df[(df[target_col] >= lower_bound) & (df[target_col] <= upper_bound)].copy()

print("Rows AFTER removing outliers:", len(df_cleaned))
print("Removed rows count:", len(df) - len(df_cleaned))

# 3. Boxplot AFTER outlier removal
plt.figure(figsize=(8, 4))
sns.boxplot(x=df_cleaned[target_col])
plt.title(f"{target_col} Boxplot After Removing Outliers")
plt.tight_layout()
plt.savefig("fare_after_outliers.png")
plt.close()

# 4. Final cleaned dataset save karna
df_cleaned.to_csv("final_cleaned_titanic.csv", index=False)
print("\nSaved 'final_cleaned_titanic.csv', 'fare_before_outliers.png', and 'fare_after_outliers.png'!")