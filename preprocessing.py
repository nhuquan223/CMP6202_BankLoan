# Parts of this script were drafted with Claude (Anthropic); see "Use of generative AI" in README.md.
# Data preprocessing shared by 03, 04 and 05 (they import these functions, so the steps are written once).
# Run it on its own to see the data before and after each step: python3 preprocessing.py
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

TARGET = "Personal Loan"
DROPPED_COLUMNS = ["ID", "ZIP Code"]  # a row number and a location code: no meaning as numbers
NUMERIC_COLUMNS = ["Age", "Experience", "Income", "Family", "CCAvg", "Mortgage"]
CATEGORY_COLUMNS = ["Education"]
BINARY_COLUMNS = ["Securities Account", "CD Account", "Online", "CreditCard"]

# How negative Experience is fixed in the final pipeline (compared in 03_model_comparison.py).
# Cleaning ASSUMPTION: a negative number of years is impossible, so it is read as "no experience yet" (0).
# The true values are unknown.
EXPERIENCE_METHOD = "zero"


# ---------- Step 1: separate the target and drop the identifier columns ----------
def split_features_target(df):
    X = df.drop(columns=[TARGET] + DROPPED_COLUMNS)
    y = df[TARGET]
    return X, y


# ---------- Step 2: fix the negative Experience values ----------
# "zero":   replace them by 0 (fixed rule, nothing is learnt from the data)
# "median": mark them as missing; the median is then filled in by the pipeline, inside each fold
def fix_negative_experience(X, method):
    X = X.copy()
    if method == "zero":
        X["Experience"] = X["Experience"].clip(lower=0)
    elif method == "median":
        X["Experience"] = X["Experience"].where(X["Experience"] >= 0)  # negative -> NaN
    return X


# ---------- Step 3: fill missing values, scale the numbers, one-hot encode Education ----------
def build_preprocessor(X):
    numeric = [column for column in NUMERIC_COLUMNS if column in X.columns]  # some may have been removed
    # SimpleImputer only has an effect with the "median" method, which creates missing values.
    # With "zero" (the final pipeline) there is nothing to fill, so it leaves the data unchanged.
    numeric_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("education", OneHotEncoder(), CATEGORY_COLUMNS),
        ("binary", "passthrough", BINARY_COLUMNS),  # already 0/1: kept unchanged
    ], verbose_feature_names_out=False)


# ---------- Step 4: join the preprocessing and the model ----------
# In cross-validation the whole pipeline is fitted on the training folds only,
# so the median, the means and the standard deviations never come from the validation fold.
def build_pipeline(model, X):
    return Pipeline([("preprocess", build_preprocessor(X)), ("model", model)])


# ---------- The four models, with their starting settings ----------
def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }


# ---------- Show each step on the training set ----------
if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    train = pd.read_csv("data/processed/train.csv")
    print("Training set from 01_data_understanding.py:", train.shape)

    print("\n--- Step 1: target separated, ID and ZIP Code dropped")
    X, y = split_features_target(train)
    print("X:", X.shape, "| y:", y.shape, "| columns of X:", list(X.columns))

    print("\n--- Step 2: negative Experience")
    negative = X["Experience"] < 0
    print("Rows with negative Experience:", negative.sum(), "| their Age:",
          X.loc[negative, "Age"].min(), "to", X.loc[negative, "Age"].max())
    X_zero = fix_negative_experience(X, "zero")
    X_median = fix_negative_experience(X, "median")
    median_value = X_median["Experience"].median()  # what SimpleImputer learns on these rows
    changed = pd.DataFrame({
        "Age": X.loc[negative, "Age"],
        "Experience before": X.loc[negative, "Experience"],
        "after 'zero'": X_zero.loc[negative, "Experience"],
        "after 'median'": median_value,
    })
    print(changed.head(8))
    print("Values changed:", (X_zero["Experience"] != X["Experience"]).sum(), "| rows:", len(X_zero),
          "| columns:", X_zero.shape[1])
    print("Age - Experience for all other customers: from",
          (X["Age"] - X["Experience"])[~negative].min(), "to", (X["Age"] - X["Experience"])[~negative].max())
    print("Age - Experience after 'zero':  from", (changed["Age"] - changed["after 'zero'"]).min(),
          "to", (changed["Age"] - changed["after 'zero'"]).max())
    print("Age - Experience after 'median': from", (changed["Age"] - median_value).min(),
          "to", (changed["Age"] - median_value).max())

    print(f"\n--- Step 3: scaling and encoding (method '{EXPERIENCE_METHOD}')")
    print("Here the preprocessor is fitted on the whole training set only to show the result;")
    print("in cross-validation it is fitted again on the training folds of each split.")
    X_fixed = fix_negative_experience(X, EXPERIENCE_METHOD)
    preprocessor = build_preprocessor(X_fixed)
    X_ready = pd.DataFrame(preprocessor.fit_transform(X_fixed), columns=preprocessor.get_feature_names_out())
    print("Before:", X_fixed.shape, "| after:", X_ready.shape)
    print("Columns after:", list(X_ready.columns))
    print(X_ready.head().round(3))
    scaler = preprocessor.named_transformers_["numeric"]["scale"]
    print("\nMeans learnt by StandardScaler:", dict(zip(NUMERIC_COLUMNS, scaler.mean_.round(2).tolist())))
    print("Standard deviations learnt:   ", dict(zip(NUMERIC_COLUMNS, scaler.scale_.round(2).tolist())))
    print("After scaling, mean:", X_ready[NUMERIC_COLUMNS].mean().round(3).to_dict())
    print("After scaling, std: ", X_ready[NUMERIC_COLUMNS].std(ddof=0).round(3).to_dict())
    print("Education before:", X_fixed["Education"].value_counts().sort_index().to_dict())
    print("Education after (number of 1s):", X_ready[["Education_1", "Education_2", "Education_3"]].sum().to_dict())
    print("Binary columns unchanged:", bool(np.array_equal(X_ready[BINARY_COLUMNS].values, X_fixed[BINARY_COLUMNS].values)))
    print("Missing values after preprocessing:", int(X_ready.isna().sum().sum()))
