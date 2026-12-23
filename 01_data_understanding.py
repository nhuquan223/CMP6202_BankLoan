# Parts of this script were drafted with Claude (Anthropic); see "Use of generative AI" in README.md.
# STEP 1: understand the raw data, check its quality, then split it into a training set and a test set.
# The test set is saved here but is NOT used again until 05_final_evaluation.py.
# Run from the project folder: python3 01_data_understanding.py
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_FILE = "data/raw/Bank_Personal_Loan_Modelling.xlsx"
TARGET = "Personal Loan"
Path("data/processed").mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 80)


def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


# ---------- 1. Load the raw data (sheet "Data") ----------
title("1. RAW DATA")
df = pd.read_excel(RAW_FILE, sheet_name="Data")
print("Rows, columns:", df.shape)
print(df.head())

# ---------- 2. What each column means ----------
# The meaning is read from the sheet "Description" of the same Excel file.
title("2. COLUMNS: TYPE AND MEANING")
description = pd.read_excel(RAW_FILE, sheet_name="Description", header=None, usecols=[1, 2]).dropna()
description.columns = ["column", "meaning"]
# The two sheets list the columns in the same order ("ZIPCode" is written "ZIP Code" in the data sheet)
assert list(description["column"].str.replace(" ", "")) == list(df.columns.str.replace(" ", ""))

COLUMN_KIND = {
    "ID": "identifier", "Age": "numeric", "Experience": "numeric", "Income": "numeric",
    "ZIP Code": "identifier (location code)", "Family": "numeric (count)", "CCAvg": "numeric",
    "Education": "categorical (1, 2, 3)", "Mortgage": "numeric", "Personal Loan": "TARGET (0/1)",
    "Securities Account": "binary (0/1)", "CD Account": "binary (0/1)", "Online": "binary (0/1)",
    "CreditCard": "binary (0/1)",
}
columns_table = pd.DataFrame({
    "column": df.columns,
    "dtype": df.dtypes.astype(str).values,
    "unique values": df.nunique().values,
    "kind": [COLUMN_KIND[column] for column in df.columns],
    "meaning": description["meaning"].values,
})
print(columns_table.to_string(index=False))

# ---------- 3. Missing values and duplicates ----------
title("3. MISSING VALUES AND DUPLICATES")
print("Missing values per column:")
print(df.isna().sum())
print("\nDuplicated rows:", df.duplicated().sum())
print("Duplicated rows when ID is ignored:", df.drop(columns="ID").duplicated().sum())

# ---------- 4. Values that look wrong ----------
title("4. INVALID OR SUSPICIOUS VALUES")
print("Minimum and maximum of each column:")
print(df.describe().T[["min", "max"]])

print("\nNegative values per column:")
negative_counts = (df < 0).sum()
print(negative_counts[negative_counts > 0])

negative_experience = df[df["Experience"] < 0]
print("\nRows with negative Experience:", len(negative_experience))
print("Their Experience values:", negative_experience["Experience"].value_counts().to_dict())
print("Their Age: from", negative_experience["Age"].min(), "to", negative_experience["Age"].max())
print("How many of them accepted the loan:", negative_experience[TARGET].sum())

# In every row, Age - Experience is between 24 and 30: Experience follows Age very closely
age_minus_experience = df["Age"] - df["Experience"]
print("\nAge - Experience: min", age_minus_experience.min(), "max", age_minus_experience.max())

zip_digits = df["ZIP Code"].astype(str).str.len()
print("\nNumber of digits in ZIP Code:", zip_digits.value_counts().to_dict())
print("ZIP Codes that do not have 5 digits:", df.loc[zip_digits != 5, "ZIP Code"].tolist())
print("Number of different ZIP Codes:", df["ZIP Code"].nunique())

# CCAvg is per month and Income is per year (both in $000)
card_above_income = df["CCAvg"] * 12 > df["Income"]
print("\nRows where 12 x monthly card spending > annual income:", card_above_income.sum())

# ---------- 5. Target variable ----------
title("5. TARGET: PERSONAL LOAN")
counts = df[TARGET].value_counts().sort_index()
print(pd.DataFrame({"customers": counts, "percent": (counts / len(df) * 100).round(2)}))
print(f"Imbalance: about {counts[0] / counts[1]:.1f} customers said no for each customer who said yes")

# ---------- 6. Split into train (80%) and test (20%) ----------
# stratify keeps the same share of "yes" in both sets; random_state makes the split repeatable
title("6. TRAIN / TEST SPLIT")
train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=42)
train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

print("Train:", train.shape, f"share of 'yes' = {train[TARGET].mean():.4f}")
print("Test: ", test.shape, f"share of 'yes' = {test[TARGET].mean():.4f}")
print("IDs shared by train and test:", len(set(train["ID"]) & set(test["ID"])))
print("Saved data/processed/train.csv and data/processed/test.csv (the ID column identifies each row)")
