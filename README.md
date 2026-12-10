# Task 1: Data Cleaning & Preprocessing

## Objective
Clean and prepare raw data (`Titanic-Dataset.csv`) for machine learning by handling missing values, encoding categorical features, scaling numerical features, and removing outliers.

## Tools & Libraries
- Python, Pandas, NumPy
- Scikit-learn (`SimpleImputer`, `LabelEncoder`, `StandardScaler`, `MinMaxScaler`)
- Matplotlib, Seaborn

## Key Steps
1. **Exploration (`step1_explore.py`):** Checked dataset shape, data types, and missing values.
2. **Missing Values (`step2_missing_values.py`):** Imputed numerical missing values with median and categorical missing values with mode.
3. **Encoding (`step3_encoding.py`):** Applied Label Encoding and One-Hot Encoding (`pd.get_dummies`) to categorical columns.
4. **Scaling (`step4_scaling.py`):** Applied Standardization (`StandardScaler`) and Normalization (`MinMaxScaler`) to numerical features.
5. **Outliers (`step5_outliers.py`):** Plotted boxplots before and after removing `Fare` outliers using the IQR method.

## Key Files
- `step1_explore.py` – `step5_outliers.py`
- `Titanic-Dataset.csv`
- `final_cleaned_titanic.csv`
- `fare_before_outliers.png`, `fare_after_outliers.png`
