# Task 1: Data Cleaning & Preprocessing

## Dataset
- **Source:** Titanic Dataset (`Titanic-Dataset.csv`, extracted from `archive(1).zip`)

## Steps Performed
1. **Exploration:** Inspected dataset shape, data types, and missing/null values.
2. **Missing Value Imputation:** Filled missing numerical values (`Age`) using the median and categorical values (`Embarked`) using the most frequent value.
3. **Categorical Encoding:** Applied Label Encoding to `Sex` and One-Hot Encoding (`pd.get_dummies`) to `Embarked`.
4. **Feature Scaling:** Applied Standardization (`StandardScaler`) and Normalization (`MinMaxScaler`) on numerical columns.
5. **Outlier Detection & Removal:** Visualized `Fare` using boxplots before and after removing extreme outliers via the IQR method.

## Files Included
- `step1_explore.py` to `step5_outliers.py`
- `Titanic-Dataset.csv`
- `final_cleaned_titanic.csv`
- `fare_before_outliers.png` & `fare_after_outliers.png`