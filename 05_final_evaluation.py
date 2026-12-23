# Parts of this script were drafted with Claude (Anthropic); see "Use of generative AI" in README.md.
# STEP 5: train the chosen model on the whole TRAINING set and evaluate it ONCE on the TEST set.
# This is the only script that reads data/processed/test.csv. Nothing is chosen or changed after it.
# Run from the project folder: python3 05_final_evaluation.py   (after 04_hyperparameter_tuning.py)
import json
import warnings

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, accuracy_score,
                             average_precision_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from preprocessing import build_pipeline, fix_negative_experience, get_models, split_features_target

pd.set_option("display.width", 200)
plt.rcParams["font.size"] = 11  # readable in a Word report and on slides

# numpy on this Mac uses Apple's Accelerate library, which raises false "encountered in matmul" warnings
# when Logistic Regression multiplies matrices. Checked: the numbers stay finite and equal a plain sum.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


def save_figure(fig, file_name):
    fig.tight_layout()
    fig.savefig("figures/" + file_name, dpi=150)
    plt.close(fig)
    print("Saved figures/" + file_name)


# Six scores from the true labels, the predicted labels (0/1) and the predicted probabilities of "yes"
def all_scores(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "average_precision": average_precision_score(y_true, y_prob),
    }


# ---------- 1. Load the chosen configuration and the data ----------
with open("results/best_params.json") as file:
    config = json.load(file)
title(f"1. FINAL MODEL: {config['model']}")
print("Settings:", config["params"] if config["params"] else "starting settings (see preprocessing.py)")
print("Negative Experience handled with method:", config["experience_method"])

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")
X_train_raw, y_train = split_features_target(train)
X_test_raw, y_test = split_features_target(test)
X_train = fix_negative_experience(X_train_raw, config["experience_method"])
X_test = fix_negative_experience(X_test_raw, config["experience_method"])
print("Train:", X_train.shape, "| Test:", X_test.shape)

# ---------- 2. Train on the whole training set ----------
model = build_pipeline(get_models()[config["model"]], X_train).set_params(**config["params"])
model.fit(X_train, y_train)

# ---------- 3. Scores: train, validation (5-fold CV from step 4) and test ----------
title("3. TRAIN vs VALIDATION vs TEST")
train_scores = all_scores(y_train, model.predict(X_train), model.predict_proba(X_train)[:, 1])
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]  # probability of "yes" (class 1)
test_scores = all_scores(y_test, y_pred, y_prob)
table = pd.DataFrame({"train": train_scores, "validation (CV mean)": config["validation_scores"], "test": test_scores})
print(table.round(4))
table.to_csv("results/final_scores.csv")
print("Saved results/final_scores.csv")

title("4. CLASSIFICATION REPORT (test set)")
print(classification_report(y_test, y_pred, target_names=["No loan (0)", "Loan (1)"], digits=3))
print("Confusion matrix (rows = actual 0, 1; columns = predicted 0, 1):")
print(confusion_matrix(y_test, y_pred))

# ---------- Figure 11: confusion matrix ----------
fig, ax = plt.subplots(figsize=(6.5, 5))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["No (0)", "Yes (1)"], cmap="Blues", ax=ax)
ax.set_title("Confusion matrix (test set, threshold 0.5)")
ax.set_xlabel("Predicted: accepts the loan?")
ax.set_ylabel("Actual: accepted the loan?")
save_figure(fig, "11_confusion_matrix.png")

# ---------- Figure 12: ROC curve ----------
fig, ax = plt.subplots(figsize=(6.5, 6))
RocCurveDisplay.from_predictions(y_test, y_prob, name=config["model"], ax=ax)
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random guess (AUC = 0.5)")
ax.set_title("ROC curve (test set)")
ax.set_xlabel("False positive rate (share of 'no' customers wrongly flagged)")
ax.set_ylabel("True positive rate (recall)")
ax.legend(loc="lower right")
save_figure(fig, "12_roc_curve.png")

# ---------- Figure 13: precision-recall curve ----------
fig, ax = plt.subplots(figsize=(6.5, 6))
PrecisionRecallDisplay.from_predictions(y_test, y_prob, name=config["model"], ax=ax)
ax.axhline(y_test.mean(), color="gray", linestyle="--", label=f"Random guess (AP = {y_test.mean():.3f})")
ax.set_title("Precision-recall curve (test set)")
ax.set_xlabel("Recall (share of real 'yes' customers found)")
ax.set_ylabel("Precision (share of flagged customers who say 'yes')")
ax.legend(loc="center left")  # away from the curve and from the random-guess line
save_figure(fig, "13_precision_recall_curve.png")

# ---------- Figure 14: feature importance of the Random Forest ----------
# It shows which columns the forest relies on most to make its predictions (not cause and effect).
title("5. FEATURE IMPORTANCE")
fitted_model = model.named_steps["model"]
if hasattr(fitted_model, "feature_importances_"):  # trees and forests have it
    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    importance = pd.Series(fitted_model.feature_importances_, index=feature_names).sort_values()
    print(importance.sort_values(ascending=False).round(4).to_string())
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(importance.index, importance.values, color="tab:blue")
    ax.set_title(f"Feature importance of the final {config['model']}")
    ax.set_xlabel("Importance (mean decrease in impurity, sums to 1)")
    ax.set_ylabel("Feature (after preprocessing)")
    save_figure(fig, "14_feature_importance.png")
else:
    print("This model has no feature_importances_, so Figure 14 is not drawn.")
