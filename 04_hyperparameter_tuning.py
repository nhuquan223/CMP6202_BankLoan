# Parts of this script were drafted with Claude (Anthropic); see "Use of generative AI" in README.md.
# STEP 4: tune the model chosen in step 3 with GridSearchCV (5-fold CV on the TRAINING set only).
# The tuned settings are kept only if they are clearly better than the starting settings.
# Run from the project folder: python3 04_hyperparameter_tuning.py   (after 03_model_comparison.py)
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from preprocessing import (EXPERIENCE_METHOD, build_pipeline, fix_negative_experience, get_models,
                           split_features_target)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 120)
plt.rcParams["font.size"] = 11  # readable in a Word report and on slides

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # same folds as step 3
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1",
           "roc_auc": "roc_auc", "average_precision": "average_precision"}

# Small grid for the Random Forest ("model__" = the step called "model" in the pipeline)
PARAM_GRID = {
    "model__n_estimators": [100, 300],         # number of trees
    "model__max_depth": [None, 5, 10],         # how deep each tree can grow (None = no limit)
    "model__min_samples_split": [2, 5, 10],    # rows needed in a node before it can be split
    "model__min_samples_leaf": [1, 2, 4],      # rows needed in each final leaf
}

# Rule fixed BEFORE looking at the results: keep the tuned settings only if the average precision
# rises by at least 0.005 and is higher in at least 4 of the 5 folds
MIN_GAIN = 0.005
MIN_FOLDS_BETTER = 4


def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


# ---------- 1. Load the training data and the model chosen in step 3 ----------
train = pd.read_csv("data/processed/train.csv")
X_raw, y = split_features_target(train)
X = fix_negative_experience(X_raw, EXPERIENCE_METHOD)

comparison = pd.read_csv("results/model_comparison.csv")
main = comparison[comparison["experiment"] == "experience_" + EXPERIENCE_METHOD]
model_name = main.sort_values("average_precision_mean", ascending=False).iloc[0]["model"]
title(f"1. MODEL TO TUNE: {model_name}")
print(main[["model", "average_precision_mean", "f1_mean", "precision_mean", "recall_mean"]].round(4).to_string(index=False))
# The grid above is written for the Random Forest: stop here if step 3 chose another model
assert model_name == "Random Forest", "Step 3 chose " + model_name + ": write a grid for that model first"

# ---------- 2. Grid search ----------
title("2. GRID SEARCH")
search = GridSearchCV(build_pipeline(get_models()[model_name], X), PARAM_GRID,
                      scoring="average_precision", cv=cv, return_train_score=True)
search.fit(X, y)
grid_results = pd.DataFrame(search.cv_results_)  # one row per setting tried
print("Settings tried:", len(grid_results), "| models fitted:", len(grid_results) * 5)
print("Best settings:", search.best_params_)
print(f"Best average precision (mean of the 5 folds): {search.best_score_:.4f}")

print("\nTop 10 settings:")
top = grid_results.sort_values("rank_test_score").head(10)
print(top[["params", "mean_test_score", "std_test_score", "mean_train_score"]].round(4).to_string(index=False))

# Effect of each parameter: mean score of all settings that use each value
print("\nMean validation average precision for each value of each parameter:")
for parameter in PARAM_GRID:
    values = grid_results["param_" + parameter].astype(str)  # as text, so that None is shown as "None"
    effect = grid_results.groupby(values)["mean_test_score"].mean()
    print(f"\n{parameter.replace('model__', '')}:")
    print(effect.round(4).to_string())

# ---------- 3. Starting settings vs tuned settings on the same 5 folds ----------
title("3. STARTING SETTINGS vs TUNED SETTINGS")
default_pipeline = build_pipeline(get_models()[model_name], X)
tuned_pipeline = build_pipeline(get_models()[model_name], X).set_params(**search.best_params_)
default_scores = cross_validate(default_pipeline, X, y, cv=cv, scoring=SCORING, return_train_score=True)
tuned_scores = cross_validate(tuned_pipeline, X, y, cv=cv, scoring=SCORING, return_train_score=True)

comparison_rows = []
for setting, scores in [("starting settings", default_scores), ("tuned settings", tuned_scores)]:
    row = {"settings": setting,
           "train acc": f"{scores['train_accuracy'].mean():.3f} ± {scores['train_accuracy'].std():.3f}",
           "train avg precision": f"{scores['train_average_precision'].mean():.3f}"}
    for metric in SCORING:
        row[metric] = f"{scores['test_' + metric].mean():.3f} ± {scores['test_' + metric].std():.3f}"
    comparison_rows.append(row)
print(pd.DataFrame(comparison_rows).to_string(index=False))

default_ap = default_scores["test_average_precision"]
tuned_ap = tuned_scores["test_average_precision"]
print("\nAverage precision in each fold:")
print(pd.DataFrame({"fold": [1, 2, 3, 4, 5], "starting": default_ap.round(4), "tuned": tuned_ap.round(4),
                    "difference": (tuned_ap - default_ap).round(4)}).to_string(index=False))

gain = tuned_ap.mean() - default_ap.mean()
folds_better = int((tuned_ap > default_ap).sum())
use_tuned = bool(gain >= MIN_GAIN and folds_better >= MIN_FOLDS_BETTER)
print(f"\nGain: {gain:+.4f} | tuned better in {folds_better} of 5 folds")
if use_tuned:
    print("Decision: use the TUNED settings")
else:
    print("Decision: keep the STARTING settings (gain not convincing)")

# ---------- 4. Save the chosen configuration for step 5 ----------
if use_tuned:
    chosen_params = search.best_params_
    chosen_scores = tuned_scores
else:
    chosen_params = {}
    chosen_scores = default_scores

# Mean validation score of the chosen settings, kept so that step 5 can compare it with the test score
validation_scores = {}
for metric in SCORING:
    validation_scores[metric] = round(float(chosen_scores["test_" + metric].mean()), 4)

config = {
    "model": model_name,
    "experience_method": EXPERIENCE_METHOD,
    "use_tuned_params": use_tuned,
    "params": chosen_params,
    "best_grid_params": search.best_params_,
    "cv_average_precision_starting": round(float(default_ap.mean()), 4),
    "cv_average_precision_tuned": round(float(tuned_ap.mean()), 4),
    "validation_scores": validation_scores,
}
with open("results/best_params.json", "w") as file:
    json.dump(config, file, indent=2)
print("\nSaved results/best_params.json")
print(json.dumps(config, indent=2))

# ---------- Figure 10: average precision fold by fold ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
folds = [1, 2, 3, 4, 5]
ax.plot(folds, default_ap, marker="o", label=f"Starting settings (mean {default_ap.mean():.3f})")
ax.plot(folds, tuned_ap, marker="s", label=f"Tuned settings (mean {tuned_ap.mean():.3f})")
ax.set_xticks(folds)
ax.set_xlabel("Cross-validation fold")
ax.set_ylabel("Average precision (0 to 1)")
ax.set_title(f"{model_name}: starting vs tuned settings in each fold")
ax.legend()
fig.tight_layout()
fig.savefig("figures/10_tuning_by_fold.png", dpi=150)
plt.close(fig)
print("Saved figures/10_tuning_by_fold.png")
