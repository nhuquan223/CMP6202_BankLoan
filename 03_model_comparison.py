# Parts of this script were drafted with Claude (Anthropic); see "Use of generative AI" in README.md.
# STEP 3: compare 4 models with 5-fold cross-validation on the TRAINING set, plus a few simple experiments.
# The test set is NOT used here.
# Run from the project folder: python3 03_model_comparison.py
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

from preprocessing import (EXPERIENCE_METHOD, build_pipeline, fix_negative_experience, get_models,
                           split_features_target)

Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
plt.rcParams["font.size"] = 11  # readable in a Word report and on slides

# numpy on this Mac uses Apple's Accelerate library, which raises false "encountered in matmul" warnings
# when Logistic Regression multiplies matrices. Checked: the numbers stay finite and equal a plain sum.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

# Python prints the full path of the library in each warning. The outputs are published, so the home
# folder is replaced by "~". The warnings themselves are still shown, with the same text.
default_format = warnings.formatwarning


def format_without_home(message, category, filename, lineno, line=None):
    text = default_format(message, category, filename, lineno, line)
    return text.replace(str(Path.home()), "~")


warnings.formatwarning = format_without_home

# Same folds for every model and every experiment
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",  # Average Precision (AP), weighted by recall increments
}


def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


# Run 5-fold CV and return one row: mean and standard deviation of each score
def evaluate(experiment, model_name, estimator, X, y):
    scores = cross_validate(estimator, X, y, cv=cv, scoring=SCORING, return_train_score=True)
    row = {"experiment": experiment, "model": model_name}
    for metric in ["accuracy", "average_precision"]:
        row["train_" + metric + "_mean"] = scores["train_" + metric].mean()
        row["train_" + metric + "_std"] = scores["train_" + metric].std()
    for metric in SCORING:
        row[metric + "_mean"] = scores["test_" + metric].mean()
        row[metric + "_std"] = scores["test_" + metric].std()
    return row


# Print rows as "mean ± std" (std = standard deviation between the 5 folds)
def print_table(rows):
    table = pd.DataFrame(rows)
    shown = pd.DataFrame({"model": table["model"]})
    columns = {"train_accuracy": "train acc", "accuracy": "valid acc", "precision": "precision",
               "recall": "recall", "f1": "F1", "roc_auc": "ROC-AUC", "average_precision": "avg precision"}
    for metric, name in columns.items():
        shown[name] = table[metric + "_mean"].round(3).astype(str) + " ± " + table[metric + "_std"].round(3).astype(str)
    print(shown.to_string(index=False))


train = pd.read_csv("data/processed/train.csv")
X_raw, y = split_features_target(train)
print("Training set:", X_raw.shape, "| share of 'yes':", round(y.mean(), 4))
all_rows = []

# ---------- A. Reference set-up: negative Experience -> missing -> median (filled inside each fold) ----------
title("A. REFERENCE SET-UP (negative Experience filled with the median)")
X_median = fix_negative_experience(X_raw, "median")
rows_median = []
for name, model in get_models().items():
    rows_median.append(evaluate("experience_median", name, build_pipeline(model, X_median), X_median, y))
print_table(rows_median)
all_rows += rows_median

# ---------- B. Negative Experience replaced by 0 ----------
title("B. NEGATIVE EXPERIENCE REPLACED BY 0")
X_zero = fix_negative_experience(X_raw, "zero")
rows_zero = []
for name, model in get_models().items():
    rows_zero.append(evaluate("experience_zero", name, build_pipeline(model, X_zero), X_zero, y))
print_table(rows_zero)
all_rows += rows_zero
print("\nDifference in average precision (zero - median):")
for row_zero, row_median in zip(rows_zero, rows_median):
    print(f"  {row_zero['model']:20s} {row_zero['average_precision_mean'] - row_median['average_precision_mean']:+.4f}")

# The rest of the script uses the method chosen in preprocessing.py
X = fix_negative_experience(X_raw, EXPERIENCE_METHOD)
if EXPERIENCE_METHOD == "zero":
    main_rows = rows_zero
else:
    main_rows = rows_median
print(f"\nMethod used from here on: '{EXPERIENCE_METHOD}'")

# ---------- C. Before and after preprocessing ----------
# "Before": the models get the columns as they are (no scaling, Education as 1/2/3, negative Experience kept)
title("C. WITHOUT PREPROCESSING (raw columns, only ID and ZIP Code removed)")
rows_raw = []
for name, model in get_models().items():
    rows_raw.append(evaluate("no_preprocessing", name, model, X_raw, y))
print_table(rows_raw)
all_rows += rows_raw
print("\nAverage precision: without -> with preprocessing")
for row_raw, row_main in zip(rows_raw, main_rows):
    print(f"  {row_raw['model']:20s} {row_raw['average_precision_mean']:.4f} -> {row_main['average_precision_mean']:.4f}")

# ---------- D. Random Forest with class_weight="balanced" ----------
# "balanced" gives the rare class ("yes") a bigger weight during training
title('D. RANDOM FOREST WITHOUT / WITH class_weight="balanced"')
balanced_forest = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
row_balanced = evaluate("random_forest_balanced", "Random Forest (balanced)",
                        build_pipeline(balanced_forest, X), X, y)
for row in main_rows:
    if row["model"] == "Random Forest":
        row_forest = row
print_table([row_forest, row_balanced])
all_rows.append(row_balanced)

# ---------- E. Without Income and CCAvg ----------
# Do the models still work without the two strongest columns found in the EDA?
title("E. WITHOUT INCOME AND CCAVG")
X_reduced = X.drop(columns=["Income", "CCAvg"])
rows_reduced = []
for name, model in get_models().items():
    rows_reduced.append(evaluate("without_income_ccavg", name, build_pipeline(model, X_reduced), X_reduced, y))
print_table(rows_reduced)
all_rows += rows_reduced

# ---------- F. Overfitting check: training score vs validation score ----------
title("F. OVERFITTING CHECK (training folds vs validation fold)")
overfitting = pd.DataFrame(main_rows)[["model", "train_accuracy_mean", "accuracy_mean",
                                       "train_average_precision_mean", "average_precision_mean"]]
overfitting.columns = ["model", "train acc", "valid acc", "train avg precision", "valid avg precision"]
overfitting["acc gap"] = overfitting["train acc"] - overfitting["valid acc"]
overfitting["avg precision gap"] = overfitting["train avg precision"] - overfitting["valid avg precision"]
print(overfitting.round(4).to_string(index=False))

# ---------- Save all results ----------
results = pd.DataFrame(all_rows)
results.to_csv("results/model_comparison.csv", index=False)
print("\nSaved results/model_comparison.csv")

# ---------- Figure 08: the four models (main set-up) ----------
main = pd.DataFrame(main_rows).set_index("model")
metric_names = {"average_precision": "Average precision", "f1": "F1-score", "precision": "Precision",
                "recall": "Recall"}
means = pd.DataFrame()
stds = pd.DataFrame()
for metric, name in metric_names.items():
    means[name] = main[metric + "_mean"]
    stds[name] = main[metric + "_std"]
fig, ax = plt.subplots(figsize=(10, 5))
means.plot(kind="bar", yerr=stds, capsize=3, rot=0, width=0.8, ax=ax)  # one group of bars per model
ax.set_ylim(0, 1.25)  # room at the top for the legend
ax.set_xlabel("Model")
ax.set_ylabel("Score (0 to 1)")
ax.set_title("5-fold cross-validation on the training set (bar = mean, line = ± 1 std)")
ax.legend(loc="upper center", ncol=4)
fig.tight_layout()
fig.savefig("figures/08_model_comparison.png", dpi=150)
plt.close(fig)
print("Saved figures/08_model_comparison.png")

# ---------- Figure 09: average precision with and without preprocessing, and without Income/CCAvg ----------
settings = {"Without preprocessing": rows_raw, "With preprocessing": main_rows,
            "With preprocessing, without Income and CCAvg": rows_reduced}
ap_means = pd.DataFrame()
ap_stds = pd.DataFrame()
for label, rows in settings.items():
    table = pd.DataFrame(rows).set_index("model")
    ap_means[label] = table["average_precision_mean"]
    ap_stds[label] = table["average_precision_std"]
fig, ax = plt.subplots(figsize=(10, 5))
ap_means.plot(kind="bar", yerr=ap_stds, capsize=3, rot=0, width=0.8, ax=ax)
ax.axhline(y.mean(), color="black", linestyle="--", label=f"Random guess ({y.mean():.3f})")
ax.set_ylim(0, 1.3)  # room at the top for the legend
ax.set_xlabel("Model")
ax.set_ylabel("Average precision (0 to 1)")
ax.set_title("Average precision in 5-fold cross-validation under three set-ups")
ax.legend(loc="upper center", ncol=2, fontsize=9)
fig.tight_layout()
fig.savefig("figures/09_preprocessing_and_features.png", dpi=150)
plt.close(fig)
print("Saved figures/09_preprocessing_and_features.png")

# ---------- Model chosen for tuning: highest average precision in the main set-up ----------
best_model = main["average_precision_mean"].idxmax()  # name of the model with the highest value
print(f"\nHighest average precision: {best_model} ({main.loc[best_model, 'average_precision_mean']:.4f})")
