# Predicting Customer Acceptance of Personal Loan Offers Using Machine Learning

Individual coursework for **CMP6202 Artificial Intelligence and Machine Learning** (2026–27).
The project builds and evaluates supervised machine learning models that predict whether a bank customer
accepts a personal loan offer, using the public *Bank_Loan_modelling* dataset.

## Contents

- [Project overview](#project-overview)
- [Research questions](#research-questions)
- [Dataset](#dataset)
- [Data splitting and leakage control](#data-splitting-and-leakage-control)
- [Repository structure](#repository-structure)
- [Environment and installation](#environment-and-installation)
- [Reproducing the results](#reproducing-the-results)
- [Data preprocessing](#data-preprocessing)
- [Exploratory data analysis](#exploratory-data-analysis)
- [Experimental design](#experimental-design)
- [Evaluation metrics](#evaluation-metrics)
- [Model comparison](#model-comparison)
- [Hyperparameter tuning](#hyperparameter-tuning)
- [Final results on the test set](#final-results-on-the-test-set)
- [Feature importance](#feature-importance)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [Warnings](#warnings)
- [References](#references)
- [Use of generative AI](#use-of-generative-ai)

## Project overview

**Task.** Supervised binary classification. The target is `Personal Loan`:

| Value | Meaning |
|---|---|
| 1 | The customer accepted the personal loan offer in the last campaign |
| 0 | The customer did not accept the offer |

**Business context.** The setting is marketing analytics. A retail bank wants to decide which customers to contact
in a personal loan campaign. A model that ranks customers by their predicted probability of acceptance lets a
campaign reach more likely acceptors with fewer contacts.

**What this project is not.** The target records whether an *offer was accepted*. It is not loan approval,
loan default, credit scoring, credit risk or repayment prediction, and it is not term deposit subscription
(a different "bank marketing" problem). The model must not be used to make lending decisions.

**Outputs.** The coursework report is `CMP6202_BankLoan_Report.docx` (with `CMP6202_BankLoan_Report.pdf`), and the
annotated notebook is `CMP6202_report.ipynb`. This README explains how the code is organised and how to
reproduce the results.

## Research questions

- **RQ1:** Which machine learning model performs best in predicting customers' acceptance of personal loan offers?
- **RQ2:** How do data preprocessing and class weighting affect model performance?
- **RQ3:** How important are income and credit card spending in predicting personal loan acceptance?

## Dataset

| Item | Details |
|---|---|
| Source | Jacob, S. (n.d.) *Bank_Loan_modelling*, Kaggle: <https://www.kaggle.com/datasets/itsmesunil/bank-loan-modelling> |
| Licence | **CC0: Public Domain**, as shown on the Kaggle page (checked 18 and 22 December 2026) |
| File | `data/raw/Bank_Personal_Loan_Modelling.xlsx`; sheet `Data` (the data) and sheet `Description` (column meanings) |
| SHA-256 of the file used | `b793bfe5eb854ed0d7f6b8be2aaf3e4ee590840f0881eb49607c56ae5f97b67e` |
| Size | 5,000 rows and 14 columns |
| Target balance | 480 acceptors (9.6%) and 4,520 non-acceptors (90.4%) |

**Simulated data.** The `Description` sheet names the data "UniversalBank". The course data dictionary by Gedeck
(n.d.) describes UniversalBank as "a synthetic dataset used in the Wiley book series Machine Learning for Business
Analytics" (see also Shmueli et al., 2020). The rows are not records of real customers, so the results describe
this simulated bank only.

*Number of rows.* The data dictionary page says 500 observations, but the data file linked from that page
(`UniversalBank.csv.gz`) has 5,000 rows and 14 columns, like the Kaggle file. A comparison made during development
(not part of the scripts) found the two files equal once `CCAvg` is rounded to 2 decimals. In the Kaggle file,
133 `CCAvg` values carry more decimals, for example 2.6667 instead of 2.67.

**Attributes** (units from the `Description` sheet, printed in `results/01_output.txt`):

| Attribute | Type | Meaning |
|---|---|---|
| `ID` | Identifier | Customer number (dropped) |
| `Age` | Numeric | Age in completed years |
| `Experience` | Numeric | Years of professional experience |
| `Income` | Numeric | **Annual** income ($000) |
| `ZIP Code` | Identifier | Home ZIP code, 467 distinct values (dropped) |
| `Family` | Numeric | Family size, 1–4 |
| `CCAvg` | Numeric | Average credit card spending **per month** ($000) |
| `Education` | Categorical | 1 Undergraduate; 2 Graduate; 3 Advanced/Professional |
| `Mortgage` | Numeric | Value of the house mortgage ($000) |
| `Personal Loan` | Binary target | Accepted the offer in the last campaign |
| `Securities Account`, `CD Account`, `Online`, `CreditCard` | Binary | Existing products and services |

The dataset licence covers the data only. No licence has been chosen yet for the source code in this repository.

## Data splitting and leakage control

1. **File-level checks on all 5,000 rows** (`01_data_understanding.py`):
   - missing values (none) and duplicates (none);
   - minimum and maximum of each column, and the balance of the target.

   These checks describe the file; no model is fitted and nothing is learnt from them. One check uses the
   target: among the 52 rows with a negative `Experience` (−1 to −3, all aged 23–29), none accepted the offer.
2. **Stratified 80/20 split** with `train_test_split(stratify=y, random_state=42)`:

   | Set | Rows | Acceptors | Rows with negative `Experience` |
   |---|---|---|---|
   | Training (`data/processed/train.csv`) | 4,000 | 384 (9.6%) | 39 |
   | Test (`data/processed/test.csv`) | 1,000 | 96 (9.6%) | 13 |

   The two sets share no `ID`.
3. **Training set only.** The detailed EDA (`02`), the fitting of every preprocessing step, the model comparison
   (`03`) and the tuning (`04`) use the training set only.
4. **Test set used once.** `05_final_evaluation.py` is the only script that reads `test.csv`. It was run once,
   after the model and its settings were fixed. Nothing was changed after it.

## Repository structure

```text
data/raw/Bank_Personal_Loan_Modelling.xlsx   original dataset (never modified)
data/processed/train.csv, test.csv           stratified 80/20 split written by 01
figures/                                     PNG figures 01–14 written by 02–05
results/                                     saved console outputs, tables and best_params.json
01_data_understanding.py                     data checks, target balance, train/test split
02_eda.py                                    exploratory data analysis on the training set
preprocessing.py                             shared preprocessing, imported by 03, 04 and 05
03_model_comparison.py                       4 models, 5-fold cross-validation, set-ups A–F
04_hyperparameter_tuning.py                  grid search for the selected model and adoption rule
05_final_evaluation.py                       single evaluation of the final model on the test set
CMP6202_report.ipynb                         annotated notebook (code, saved outputs and discussion)
requirements.txt                             pinned package versions
.gitignore                                   files kept out of version control
```

The coursework report (`CMP6202_BankLoan_Report.docx` and `.pdf`) is kept in the project folder for submission but is
excluded from version control by `.gitignore`.

The figure files are numbered by the scripts (01–14). The report renumbers the figures it uses (Figures 1–12).

## Environment and installation

The saved results were produced on macOS with **Python 3.9.6** and these packages (`requirements.txt`):

| Package | Version | Used for |
|---|---|---|
| pandas | 2.3.3 | data handling |
| numpy | 2.0.2 | numerical computing (installed with pandas and scikit-learn) |
| scikit-learn | 1.6.1 | models, pipelines, cross-validation, metrics |
| matplotlib | 3.9.4 | figures |
| seaborn | 0.13.2 | figures in `02_eda.py` |
| openpyxl | 3.1.5 | lets `pandas.read_excel` read the `.xlsx` file in `01` |
| ipykernel | 6.31.0 | Python kernel for the notebook (also installs IPython) |

Install from the project folder in a virtual environment (the environment folder is not part of the repository):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`openpyxl` must be installed: without it, pandas cannot read the `.xlsx` file and `01_data_understanding.py` stops.
`requirements.txt` does not include a Jupyter front end. To open and run the notebook, use an editor or
application that can work with an `ipykernel` kernel, such as VS Code with its Jupyter extension, Jupyter
Notebook or JupyterLab.

**Verification status** (checked on 23 December 2026, macOS on Apple silicon, Python 3.9.6):

| Check | Status |
|---|---|
| Environment installation | **Verified.** In a new virtual environment, `pip install -r requirements.txt` installed every pinned version from PyPI wheels; `pip check` found no conflicts, and all packages and the notebook's `IPython.display` imports loaded |
| Dataset loading | **Verified.** pandas with openpyxl read sheet `Data` of the Excel file: 5,000 rows × 14 columns, with the expected column names and the `Personal Loan` target |
| Source code | **Inspected.** All scripts and notebook code cells were syntax-checked and their imports resolved, without running them |
| Full experimental reproduction | **Verified on 30 December 2026** (same Mac, new virtual environment with the pinned versions). All six scripts ran without errors in the order of Workflow B. Their printed output was the same as the saved `results/*_output.txt` files, except for the folder of the Python packages in the warning text. `train.csv`, `test.csv`, `model_comparison.csv`, `best_params.json`, `final_scores.csv` and `figures/11`–`14` were the same byte for byte. `figures/01`–`10` showed the same content, with very small differences in how lines and text are drawn. The notebook ran from top to bottom in a new kernel with no errors |

Only the direct dependencies are pinned. Indirect ones (for example SciPy, joblib and threadpoolctl) may resolve to
newer versions in a later installation. Other Python versions have not been tested with these pinned versions.

## Reproducing the results

All commands are run from the project folder, because every script uses paths relative to it.

### Workflow A: reading the saved notebook

`CMP6202_report.ipynb` contains its saved outputs: printed results, figures and the source code of each
script, shown with `display(Code(...))`. It can be read without running anything, for example on GitHub or in a
Jupyter viewer.

### Workflow B: full reproduction from the raw dataset

Run the scripts in this order. `> file 2>&1` saves the printed output and any warnings. The shell opens
`results/01_output.txt` before `01` starts, so the folders are created first.

```bash
mkdir -p results figures data/processed
python3 01_data_understanding.py    > results/01_output.txt 2>&1
python3 02_eda.py                   > results/02_output.txt 2>&1
python3 preprocessing.py            > results/preprocessing_output.txt 2>&1   # optional: shows each step
python3 03_model_comparison.py      > results/03_output.txt 2>&1
python3 04_hyperparameter_tuning.py > results/04_output.txt 2>&1
# Final evaluation: run once, after the model was fixed. The test results must not be used to change the model.
python3 05_final_evaluation.py      > results/05_output.txt 2>&1
```

| Script | Reads | Writes (overwrites if present) |
|---|---|---|
| `01_data_understanding.py` | `data/raw/Bank_Personal_Loan_Modelling.xlsx` | `data/processed/train.csv`, `data/processed/test.csv` |
| `02_eda.py` | `train.csv` | `figures/01`–`07` |
| `preprocessing.py` (run alone) | `train.csv` | nothing (prints each step) |
| `03_model_comparison.py` | `train.csv` | `results/model_comparison.csv`, `figures/08`–`09` |
| `04_hyperparameter_tuning.py` | `train.csv`, `results/model_comparison.csv` | `results/best_params.json`, `figures/10_tuning_by_fold.png` |
| `05_final_evaluation.py` | `train.csv`, `test.csv`, `results/best_params.json` | `results/final_scores.csv`, `figures/11`–`14` |

The `results/*_output.txt` files are written only by the shell redirection above, never by the scripts themselves.
Each script needs the files written by the scripts before it. `01`, `02` and `03` create `data/processed/`,
`figures/` and `results/` themselves, but `04` and `05` do not. The `mkdir -p` line covers both cases. Every random
step uses `random_state=42`.

### Running the notebook

**Run All** executes `01`, `02`, `preprocessing.py`, `03` and `04` with `%run`, so it overwrites:
- `data/processed/train.csv` and `data/processed/test.csv`;
- `figures/01`–`10`;
- `results/model_comparison.csv` and `results/best_params.json`.

It does **not** run `05_final_evaluation.py`. Section 5 shows the saved test results instead: it reads
`results/05_output.txt` and displays `figures/11`–`14`, so these files must be present. This keeps the test
evaluation to a single run. The notebook does not rewrite any `results/*_output.txt` file.

### Checks recorded only in this README

The checks below were made during development. They are not part of the scripts and cannot be confirmed from the
saved outputs.
- **Repeat run:** running all scripts twice from empty `data/processed`, `results` and `figures` folders gave the
  same numbers.
- **Reference run on Linux:** an earlier run of set-up A on Linux x86-64 (Python 3.12, scikit-learn 1.8.0,
  numpy 2.3.5):
  - gave the same AP for the four models (3 decimals) and the same Random Forest ROC-AUC (0.9964);
  - gave slightly higher Random Forest scores at the 0.5 threshold: accuracy 98.55%, precision 98.06%, recall
    86.73% and F1 91.94%, against 98.50%, 97.80%, 86.47% and 91.68% here.
- **Older library versions on this Mac:** scikit-learn 1.3.2 with numpy 1.26.4 gave the reference values. Only
  two validation customers changed label, because their predicted probability moved between 0.50 and 0.51
  (a customer at exactly 0.50 is predicted "no").
- **Second Linux check:** a separate check on Linux, carried out with the help of ChatGPT (OpenAI), gave the
  reference accuracy (98.55%) and F1 (91.94%) with both scikit-learn 1.6.1 and 1.8.0. The library version alone
  therefore does not explain the difference, and its exact cause has not been established. No setting was changed
  to match the reference.

## Data preprocessing

Preprocessing has two stages. Only the second is fitted to data.

**Before the Pipeline: fixed rules** (`split_features_target` and `fix_negative_experience` in `preprocessing.py`)
- The target is separated from the features.
- `ID` and `ZIP Code` are dropped. `ID` is a row number. `ZIP Code` has 467 codes that were not encoded; its
  near-zero correlation with the target (−0.008) does not prove that location carries no information.
- Negative `Experience`:
  - set-up B (the final pipeline) replaces it with 0, a cleaning **assumption** (no experience yet);
  - set-up A marks it as missing (`NaN`), so that the imputer inside the Pipeline fills it.

  These rules learn nothing from the data. The true values are unknown.

**Inside the scikit-learn Pipeline** (`build_preprocessor` and `build_pipeline`)

| Step | Columns | Learnt from the training data |
|---|---|---|
| `SimpleImputer(strategy="median")` | `Age`, `Experience`, `Income`, `Family`, `CCAvg`, `Mortgage` | median of each column |
| `StandardScaler()` | same numeric columns | mean and standard deviation |
| `OneHotEncoder()` | `Education` | the three categories |
| `"passthrough"` | `Securities Account`, `CD Account`, `Online`, `CreditCard` | nothing (already 0/1) |
| Estimator | all of the above | model parameters |

The whole Pipeline is passed to `cross_validate` and `GridSearchCV`, so these parameters are learnt again on the
training portion of each fold and never on the validation fold. The imputer stays in the Pipeline in every set-up;
with the zero rule there are no missing values, so it changes nothing. When the imputer is fitted on the whole
training set after negative values are marked as missing, the median it learns for `Experience` is 21 years
(`results/preprocessing_output.txt`). The medians learnt inside each fold were not saved.

No resampling (such as SMOTE) was used; class weighting was tested instead (set-up D).

## Exploratory data analysis

The EDA uses the training set only (`02_eda.py`, `results/02_output.txt`, figures 01–07).
- **Target:** 384 of 4,000 customers (9.6%) accepted. Predicting "no" for everyone would give 90.4% accuracy, so
  accuracy is not used to select models.
- **Income and card spending:**
  - median **annual** income: $142,000 for acceptors and $58,000 for non-acceptors;
  - median **monthly** card spending: $3,800 and $1,400.
- **Other attributes:** acceptance is higher for graduates and professionals, for families of three or four, and for
  holders of a certificate of deposit account.
- **Correlation with the target:** `Income` 0.497, `CCAvg` 0.366, `CD Account` 0.337. These are associations,
  not causes. `Age` and `Experience` are almost redundant (correlation 0.99).
- **Outliers (IQR rule):** the rule flags 70 incomes, 255 `CCAvg` values and 233 mortgages.
  - These customers accept far more often (33–43% against 9.6%).
  - The values lie within plausible ranges, so they were kept. Individual observations were not verified.
  - The only clearly impossible values are the 52 negative `Experience` entries.
- **Possible data-quality issue:** 14 rows have 12 × monthly card spending above annual income. They were kept,
  because this is unusual but not impossible.

## Experimental design

All models use the same folds: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set,
with about 77 acceptors per validation fold.

The four models (`get_models()` in `preprocessing.py`):
- `LogisticRegression(max_iter=1000)`;
- `DecisionTreeClassifier(random_state=42)`;
- `KNeighborsClassifier(n_neighbors=5)`;
- `RandomForestClassifier(n_estimators=100, random_state=42)`.

`03_model_comparison.py` runs five experimental set-ups (A–E) and one analysis of the results (F):

| Label | Configuration | Models |
|---|---|---|
| A | Negative `Experience` → median (imputed inside the Pipeline) | all four |
| B | Negative `Experience` → 0, with the full Pipeline (**main set-up**) | all four |
| C | Raw columns: only `ID` and `ZIP Code` dropped; no scaling, `Education` as 1–3, negative `Experience` kept | all four |
| D | B with `class_weight="balanced"` | Random Forest only |
| E | B without `Income` and `CCAvg` | all four |
| F | Analysis of B: training-fold versus validation-fold scores (generalisation gap) | all four |

| Comparison | What it shows |
|---|---|
| B versus C | **Combined** effect of scaling, encoding and the Experience rule; single steps are not isolated |
| A versus B | Effect of the Experience treatment only |
| B versus D | Effect of class weighting for the tested Random Forest |
| B versus E | **Joint** removal of `Income` and `CCAvg`; their separate effects are not measured |

## Evaluation metrics

**Average precision (AP)** is the selection metric. scikit-learn computes it as the sum of the precision at each
threshold, weighted by the increase in recall from the previous threshold (scikit-learn developers, 2025):

$$\text{AP} = \sum_n (R_n - R_{n-1})\, P_n$$

This differs from a trapezoidal area under the precision–recall curve, which interpolates linearly between points
and can be optimistic. AP measures how well acceptors are ranked above non-acceptors. Its random baseline equals the
positive rate (0.096), and it reflects false positives more directly than ROC-AUC when negatives are the large
majority (Davis and Goadrich, 2006; Saito and Rehmsmeier, 2015).

Other reported metrics:
- **accuracy, precision, recall and F1:** computed from class predictions at the default 0.5 threshold;
- **ROC-AUC and AP:** computed from the predicted probability of class 1.

Three kinds of score are kept apart:

| Score | Data | Where |
|---|---|---|
| Training | rows the model was fitted on | `03` (accuracy and AP, set-up F), `05` (training column) |
| Cross-validation | validation folds of the training set | `03`, `04` (mean ± standard deviation over 5 folds) |
| Test | the 1,000 held-out customers, used once | `05` |

## Model comparison

Main set-up B, mean ± standard deviation over five validation folds (`results/03_output.txt`). Gap = training
minus validation AP.

| Model | AP | F1 | Precision | Recall | ROC-AUC | AP gap |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.841 ± 0.049 | 0.742 | 0.873 | 0.648 | 0.959 | 0.009 |
| Decision Tree | 0.807 ± 0.036 | 0.891 | 0.913 | 0.870 | 0.931 | 0.193 |
| KNN | 0.821 ± 0.022 | 0.747 | 0.987 | 0.602 | 0.927 | 0.130 |
| Random Forest | **0.979 ± 0.008** | 0.925 | 0.980 | 0.878 | 0.996 | 0.021 |

Cross-validated AP for each set-up:

| Set-up | Logistic Regression | Decision Tree | KNN | Random Forest |
|---|---|---|---|---|
| C: no preprocessing | 0.808 | 0.817 | 0.431 | 0.979 |
| A: Experience → median | 0.841 | 0.820 | 0.819 | 0.979 |
| B: Experience → 0 (main) | 0.841 | 0.807 | 0.821 | 0.979 |
| D: B with balanced weights | – | – | – | 0.977 |
| E: B without `Income` and `CCAvg` | 0.424 | 0.207 | 0.227 | 0.390 |

![Cross-validated scores of the four models](figures/08_model_comparison.png)

**RQ1: best model.** The Random Forest had the highest cross-validated AP: 0.979, against 0.807–0.841 for the
other models. The four models were ranked on cross-validation only; only the selected Random Forest was evaluated on
the test set.

**RQ2: preprocessing and class weighting.**
- **B versus C (combined preprocessing):**
  - KNN changed most, from 0.431 to 0.821. Scaling is the plausible main cause, but the steps were not tested
    one by one.
  - Logistic Regression rose from 0.808 to 0.841, less than one fold standard deviation.
  - The trees changed little.
- **A versus B (Experience treatment):** switching from median imputation to zero changed mean AP by less than 0.002
  for Logistic Regression, KNN and the Random Forest. For the Decision Tree, AP fell by 0.0133, which is less than
  its fold standard deviation (0.036).
- **B versus D (class weighting):** for the tested Random Forest, balanced class weights did not improve the
  results:
  - AP 0.979 → 0.977;
  - precision 0.980 → 0.964;
  - recall 0.878 → 0.870.

![Average precision with and without preprocessing, and without Income and CCAvg](figures/09_preprocessing_and_features.png)

## Hyperparameter tuning

`04_hyperparameter_tuning.py` tunes the Random Forest with `GridSearchCV` on the same five folds:
- grid of 54 combinations (270 fitted models):
  - `n_estimators` ∈ {100, 300};
  - `max_depth` ∈ {None, 5, 10};
  - `min_samples_split` ∈ {2, 5, 10};
  - `min_samples_leaf` ∈ {1, 2, 4}.
- **Adoption rule:** written in the script before the results were inspected. Tuned settings are kept only if mean
  AP rises by at least 0.005 **and** is higher in at least 4 of the 5 folds.

| Item | Value (`results/04_output.txt`, `results/best_params.json`) |
|---|---|
| Starting Random Forest | 100 trees, other settings at their defaults |
| Best grid configuration | 300 trees (`max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`) |
| Mean AP: starting → tuned | 0.9787 → 0.9824 |
| Gain | +0.0037 (required: 0.005) |
| Folds improved | 4 of 5 |
| Decision | `use_tuned_params: false`, so the **100-tree** forest is kept |

The gain is smaller than the required 0.005 and about half the fold standard deviation (about 0.008), so the
starting forest was retained. The rule is a practical adoption criterion, not a statistical significance test.
Training and prediction time was not measured.

## Final results on the test set

`05_final_evaluation.py` trains the 100-tree Random Forest on all 4,000 training customers and evaluates it once
on the 1,000 test customers (`results/final_scores.csv`, `results/05_output.txt`).

| Metric | Training | Cross-validation (mean ± std) | Test |
|---|---|---|---|
| Accuracy | 1.0000 | 0.9865 ± 0.005 | 0.9910 |
| Precision | 1.0000 | 0.9802 ± 0.019 | 0.9677 |
| Recall | 1.0000 | 0.8777 ± 0.048 | 0.9375 |
| F1 | 1.0000 | 0.9252 ± 0.027 | 0.9524 |
| ROC-AUC | 1.0000 | 0.9964 ± 0.002 | 0.9986 |
| Average precision | 1.0000 | 0.9787 ± 0.008 | 0.9903 |

Confusion matrix on the test set at the 0.5 threshold:

| | Predicted no | Predicted yes |
|---|---|---|
| **Actual no** (904) | TN = 901 | FP = 3 |
| **Actual yes** (96) | FN = 6 | TP = 90 |

The model selects 93 customers, of whom 90 accepted (precision 0.9677), and finds 90 of the 96 acceptors
(recall 0.9375). Ninety-three customers chosen at random would include about 9 acceptors.

**How to read these results**
- **Training scores:** perfect training scores show that the forest fits its training data exactly, so they must
  not be used to judge it.
- **Test versus cross-validation:**
  - Test scores slightly above cross-validation are plausible: the final model learnt from 4,000 customers, while
    each cross-validation model learnt from about 3,200.
  - With only 96 test acceptors, one customer changes recall by about one percentage point.
- **ROC curve:** the legend of `figures/12_roc_curve.png` shows "AUC = 1.00" only because it is rounded; the
  value is 0.9986.
- **Precision–recall curve:** in `figures/13_precision_recall_curve.png`, precision declines sharply as recall
  approaches 1.0, indicating that identifying the remaining acceptors requires contacting substantially more
  non-acceptors. The predicted probabilities and thresholds were not saved. Only the 0.5 operating point above is
  exact; other points can only be read approximately from the figure.

## Feature importance

The final forest's impurity-based importances (`results/05_output.txt`, `figures/14_feature_importance.png`) are
given per column *after* one-hot encoding, so `Education` appears as three columns:
- `Education_1` = 0.1186;
- `Education_2` = 0.0333;
- `Education_3` = 0.0454.

| Original attribute | Importance | Encoded columns |
|---|---|---|
| `Income` | 0.3331 | 1 |
| `Education` (grouped) | 0.1973 | 3 |
| `CCAvg` | 0.1777 | 1 |
| `Family` | 0.1064 | 1 |
| `CD Account` | 0.0523 | 1 |
| Other six attributes | 0.1330 | 6 |

**RQ3: income and card spending.**
- **Ranking:** among encoded columns, `Income` ranks first and `CCAvg` second. Among original attributes, `CCAvg`
  is third, behind grouped `Education`.
- **Together:** the two attributes hold 0.5108 of the impurity importance. Removing both (set-up E) lowered the
  forest's cross-validated AP from 0.979 to 0.390.
- **What the values do not show:**
  - Impurity importance describes how the forest uses each attribute. It is not a share of predictive
    performance, and it favours continuous variables (Strobl et al., 2007).
  - The separate contributions of `Income` and `CCAvg` to performance were not measured.
  - None of these results shows cause and effect.

![Feature importance of the final Random Forest](figures/14_feature_importance.png)

## Limitations

- **Synthetic data.** The data are simulated, and the patterns may be cleaner than in a real bank. Scores this high
  should not be expected on real customers.
- **Small number of acceptors.** There are 480 acceptors in total: about 77 per validation fold and 96 in the test
  set. Fold scores vary by several points.
- **Reused folds.** The same folds were used for comparison, tuning and the adoption decision. This can bias the
  selected cross-validation score upwards (Cawley and Talbot, 2010). The size of this bias was not measured.
- **Combined comparisons.** Preprocessing steps (B versus C) and the removal of `Income` and `CCAvg` (E) were tested
  together, not one at a time.
- **No timestamps.** Without timestamps it cannot be checked whether attributes such as `CD Account` were recorded
  before the campaign.
- **Assumed cleaning rule.** The zero rule for negative `Experience` is an assumption.
- **Unverified licence chain.** The CC0 licence is the one stated on Kaggle. The data come from a textbook teaching
  dataset, and the original publisher's terms were not checked separately.
- **Outcome, not repayment.** The target measures acceptance, not repayment. Age, family size and education may
  correlate with protected characteristics, so any real use would need a fairness review.

## Future improvements

- Choose the decision threshold from the contact budget and the value of an acceptance, using out-of-fold
  predictions rather than the test set.
- Use permutation importance or single-feature removal to separate the contributions of `Income`, `CCAvg` and
  `Education`.
- Compare gradient boosting and calibrated probabilities.
- Use nested cross-validation, or a separate validation set, to reduce selection bias.
- Validate the pipeline on the bank's own campaign data, with attributes known before the offer, and run a
  controlled pilot.

## Warnings

**Saved in the outputs**
- `results/03_output.txt` contains five `ConvergenceWarning`s, one per fold, from Logistic Regression in set-up C:
  - without scaling, the `lbfgs` solver stops at `max_iter=1000`;
  - they are left visible;
  - with preprocessing, no such warning appears in the saved output.
- `03_model_comparison.py` replaces the home folder with `~` in the warning text, so that no local path is
  published. The rest of each warning is unchanged.

**Visible only in the source code**
- `03_model_comparison.py` (lines 22–24) hides one warning: the `RuntimeWarning` whose message ends in
  "encountered in matmul". According to the script's comment, numpy on macOS uses Apple's Accelerate library,
  which raises this false warning when Logistic Regression multiplies matrices.
- `05_final_evaluation.py` (lines 19–21) contains the same filter. There it has no visible effect, because only the
  Random Forest is trained. The file is kept exactly as it was when the test set was evaluated.

**Recorded only in this README** (development checks, not part of the scripts or the saved outputs)
- The values behind the matmul warning were finite and equal to a plain sum (difference about 1e-15).
- Logistic Regression in set-up C needs about 1,000–1,200 iterations to converge. Letting it converge changed its
  average precision by 0.0002 (0.8077 to 0.8075), and the other scores did not change. With preprocessing it
  converged in 28–30 iterations.

## References

- Breiman, L. (2001) 'Random forests', *Machine Learning*, 45(1), pp. 5–32. Available at: https://doi.org/10.1023/A:1010933404324.
- Cawley, G.C. and Talbot, N.L.C. (2010) 'On over-fitting in model selection and subsequent selection bias in performance evaluation', *Journal of Machine Learning Research*, 11, pp. 2079–2107.
- Davis, J. and Goadrich, M. (2006) 'The relationship between precision-recall and ROC curves', in *Proceedings of the 23rd International Conference on Machine Learning*. Pittsburgh, PA: ACM, pp. 233–240. Available at: https://doi.org/10.1145/1143844.1143874.
- Gedeck, P. (n.d.) *Data dictionary: UniversalBank*. DS-6030 Machine Learning II course material. Available at: https://gedeck.github.io/DS-6030/datasets/UniversalBank.html (Accessed: 22 December 2026).
- Hunter, J.D. (2007) 'Matplotlib: a 2D graphics environment', *Computing in Science & Engineering*, 9(3), pp. 90–95. Available at: https://doi.org/10.1109/MCSE.2007.55.
- Jacob, S. (n.d.) *Bank_Loan_modelling* [Dataset]. Kaggle. Available at: https://www.kaggle.com/datasets/itsmesunil/bank-loan-modelling (Accessed: 22 December 2026).
- McKinney, W. (2010) 'Data structures for statistical computing in Python', in *Proceedings of the 9th Python in Science Conference*. Austin, TX, pp. 56–61. Available at: https://doi.org/10.25080/Majora-92bf1922-00a.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830.
- Saito, T. and Rehmsmeier, M. (2015) 'The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets', *PLoS ONE*, 10(3), e0118432. Available at: https://doi.org/10.1371/journal.pone.0118432.
- scikit-learn developers (2025) *sklearn.metrics.average_precision_score* (version 1.6). Available at: https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.average_precision_score.html (Accessed: 22 December 2026).
- Shmueli, G., Bruce, P.C., Gedeck, P. and Patel, N.R. (2020) *Data mining for business analytics: concepts, techniques and applications in Python*. Hoboken, NJ: Wiley.
- Strobl, C., Boulesteix, A.-L., Zeileis, A. and Hothorn, T. (2007) 'Bias in random forest variable importance measures: illustrations, sources and a solution', *BMC Bioinformatics*, 8(1), 25. Available at: https://doi.org/10.1186/1471-2105-8-25.
- Waskom, M.L. (2021) 'seaborn: statistical data visualization', *Journal of Open Source Software*, 6(60), 3021. Available at: https://doi.org/10.21105/joss.03021.

The Python libraries are cited for the tools used: pandas (McKinney, 2010), scikit-learn (Pedregosa et al., 2011),
Matplotlib (Hunter, 2007) and seaborn (Waskom, 2021). The Random Forest follows Breiman (2001).

## Use of generative AI
- **Which:** Claude (Anthropic), used through Claude Code, and ChatGPT (OpenAI).
- **What and where:** Claude drafted parts of every Python script, including the EDA script 02_eda.py, the structure
  and explanatory text of the notebook, and this README. Each script opens with a comment that says so. Claude also
  ran reproducibility checks and the final evaluation script. ChatGPT was used to check the grammar of the report.
  ChatGPT was also used for a reproduction check on Linux, which is described in *Reproducing the results*.
- **Why:** I could not yet fully understand how to write all the data processing code in this project, so I used AI
  to help me finish it and to avoid errors. I also used AI to check the grammar of the report, because I was not sure
  that my grammar was accurate enough.
- **How it was checked:** Claude helped me with the code, including the EDA code in 02_eda.py (summary statistics and
  charts). I read each script carefully and checked each input, output, table and chart, to make sure the results
  were correct. ChatGPT helped me check the grammar of the report after I had finished it, to see if there were any
  grammar errors.
- **Statement:** I confirm that this is my own work.
