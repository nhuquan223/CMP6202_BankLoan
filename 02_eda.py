# Parts of this script were drafted with Claude (Anthropic); see "Use of generative AI" in README.md.
# STEP 2: exploratory data analysis (EDA) on the TRAINING set only.
# Figures are saved in figures/, numbered in the order they are discussed.
# Run from the project folder: python3 02_eda.py
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

TARGET = "Personal Loan"
Path("figures").mkdir(exist_ok=True)
pd.set_option("display.width", 200)
plt.rcParams["font.size"] = 11  # readable in a Word report and on slides

# Axis labels with units ($000 = thousands of US dollars)
LABELS = {
    "Age": "Age (years)",
    "Experience": "Professional experience (years)",
    "Income": "Annual income ($000)",
    "CCAvg": "Credit card spending per month ($000)",
    "Mortgage": "House mortgage value ($000)",
    "Family": "Family size (people)",
}


def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


def save_figure(fig, file_name):
    fig.tight_layout()
    fig.savefig("figures/" + file_name, dpi=150)
    plt.close(fig)
    print("Saved figures/" + file_name)


train = pd.read_csv("data/processed/train.csv")
overall_rate = train[TARGET].mean() * 100
print("Training set:", train.shape)

# ---------- 1. Summary statistics ----------
title("1. SUMMARY STATISTICS (training set)")
print(train.drop(columns=["ID", "ZIP Code"]).describe().T.round(2))

# ---------- 2. Target distribution (Figure 01) ----------
title("2. TARGET DISTRIBUTION")
counts = train[TARGET].value_counts().sort_index()
print(counts)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(["Did not accept (0)", "Accepted (1)"], counts.values, color=["tab:blue", "tab:orange"])
for position, number in enumerate(counts.values):
    ax.text(position, number, f"{number} ({number / len(train):.1%})", ha="center", va="bottom")
ax.set_ylim(0, counts.max() * 1.12)  # room above the bars for the labels
ax.set_title("Personal Loan offer: accepted or not (training set)")
ax.set_xlabel("Personal Loan (target)")
ax.set_ylabel("Number of customers")
save_figure(fig, "01_target_distribution.png")

# ---------- 3. Distribution of the numeric columns (Figure 02) ----------
title("3. NUMERIC DISTRIBUTIONS")
numeric_columns = ["Age", "Experience", "Income", "CCAvg", "Mortgage"]
print("Skewness (0 = symmetric, > 1 = long right tail):")
print(train[numeric_columns].skew().round(2))
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
for ax, column in zip(axes, numeric_columns):
    if column in ["Age", "Experience"]:
        bins = range(train[column].min(), train[column].max() + 2)  # whole years: one bar per year
    else:
        bins = 30
    ax.hist(train[column], bins=bins, color="tab:blue", edgecolor="white")
    ax.axvline(train[column].median(), color="black", linestyle="--", label="Median")
    if column == "Experience":
        ax.axvline(0, color="red", linestyle=":", label="0 (values below are invalid)")
    ax.set_title(column)
    ax.set_xlabel(LABELS[column])
    ax.set_ylabel("Number of customers")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # leave room at the top for the legend
    ax.legend(fontsize=9)
axes[-1].axis("off")  # 5 plots in a 2 x 3 grid: hide the empty sixth one
fig.suptitle("Distribution of the numeric features (training set)")
save_figure(fig, "02_numeric_distributions.png")

# ---------- 4. Income and CCAvg compared with the target (Figures 03 and 04) ----------
title("4. INCOME AND CCAVG BY TARGET")
print("Median by target:")
print(train.groupby(TARGET)[["Income", "CCAvg"]].median())
boxplots = [("Income", "Annual income by loan decision (training set)", "03_income_by_loan.png"),
            ("CCAvg", "Credit card spending by loan decision (training set)", "04_ccavg_by_loan.png")]
for column, figure_title, file_name in boxplots:
    fig, ax = plt.subplots(figsize=(7, 5))
    # saturation=1 keeps the same blue and orange as Figure 01
    sns.boxplot(data=train, x=TARGET, y=column, hue=TARGET, palette=["tab:blue", "tab:orange"],
                saturation=1, legend=False, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Did not accept (0)", "Accepted (1)"])
    ax.set_title(figure_title)
    ax.set_xlabel("Personal Loan (target)")
    ax.set_ylabel(LABELS[column])
    save_figure(fig, file_name)

# ---------- 5. Acceptance rate by Education and by Family (Figure 05) ----------
title("5. ACCEPTANCE RATE BY EDUCATION AND FAMILY")
education_rate = train.groupby("Education")[TARGET].agg(["count", "mean"])
family_rate = train.groupby("Family")[TARGET].agg(["count", "mean"])
print("Education (1 = Undergrad, 2 = Graduate, 3 = Advanced/Professional):")
print(education_rate)
print("\nFamily size:")
print(family_rate)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: education level (n = number of customers in each group)
bars = axes[0].bar(["Undergrad (1)", "Graduate (2)", "Advanced/Prof. (3)"], education_rate["mean"] * 100,
                   color="tab:orange")
for bar, number in zip(bars, education_rate["count"]):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"n={number}", ha="center", va="bottom")
axes[0].axhline(overall_rate, color="black", linestyle="--", label=f"All customers ({overall_rate:.1f}%)")
axes[0].set_ylim(0, education_rate["mean"].max() * 100 * 1.2)  # room for the labels and the legend
axes[0].set_title("Acceptance rate by education level")
axes[0].set_xlabel("Education level")
axes[0].set_ylabel("Customers who accepted the loan (%)")
axes[0].legend(loc="upper left")

# Right: family size
bars = axes[1].bar(["1", "2", "3", "4"], family_rate["mean"] * 100, color="tab:orange")
for bar, number in zip(bars, family_rate["count"]):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"n={number}", ha="center", va="bottom")
axes[1].axhline(overall_rate, color="black", linestyle="--", label=f"All customers ({overall_rate:.1f}%)")
axes[1].set_ylim(0, family_rate["mean"].max() * 100 * 1.2)
axes[1].set_title("Acceptance rate by family size")
axes[1].set_xlabel(LABELS["Family"])
axes[1].set_ylabel("Customers who accepted the loan (%)")
axes[1].legend(loc="upper left")
save_figure(fig, "05_loan_rate_by_education_family.png")

# ---------- 6. Acceptance rate by the 0/1 columns (Figure 06) ----------
title("6. ACCEPTANCE RATE BY THE 0/1 COLUMNS")
binary_columns = ["Securities Account", "CD Account", "Online", "CreditCard"]
rows = []
for column in binary_columns:
    rate = train.groupby(column)[TARGET].mean() * 100  # acceptance rate (%) for value 0 and for value 1
    rows.append([rate[0], rate[1]])
binary_rate = pd.DataFrame(rows, index=binary_columns, columns=["No (0)", "Yes (1)"])
print("Acceptance rate (%):")
print(binary_rate.round(1))
print("\nCustomers with value 1:", train[binary_columns].sum().to_dict())
fig, ax = plt.subplots(figsize=(9, 5))
binary_rate.plot(kind="bar", ax=ax, color=["tab:gray", "tab:orange"], rot=0)
ax.axhline(overall_rate, color="black", linestyle="--", label=f"All customers ({overall_rate:.1f}%)")
ax.set_title("Acceptance rate: customers without (0) / with (1) each product or service")
ax.set_xlabel("Product or service of the bank")
ax.set_ylabel("Customers who accepted the loan (%)")
ax.legend(title="Customer has it?")
save_figure(fig, "06_loan_rate_by_accounts.png")

# ---------- 7. Correlation between the columns (Figure 07) ----------
title("7. CORRELATION")
correlation = train.corr()
print("Correlation with the target, strongest first:")
print(correlation[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).round(3))
print("\nAge vs Experience:", round(correlation.loc["Age", "Experience"], 3))
print("Income vs CCAvg:", round(correlation.loc["Income", "CCAvg"], 3))
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
            cbar_kws={"label": "Pearson correlation (-1 to 1)"}, ax=ax)
ax.set_title("Correlation between all columns (training set)")
save_figure(fig, "07_correlation_heatmap.png")

# ---------- 8. Outliers (IQR rule) and invalid values ----------
# A value is called an outlier here if it is below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR
title("8. OUTLIERS (IQR RULE) AND INVALID VALUES")
outlier_rows = []
for column in numeric_columns:
    q1 = train[column].quantile(0.25)
    q3 = train[column].quantile(0.75)
    low = q1 - 1.5 * (q3 - q1)
    high = q3 + 1.5 * (q3 - q1)
    is_outlier = (train[column] < low) | (train[column] > high)
    outlier_rows.append({
        "column": column, "lower limit": low, "upper limit": high,
        "outliers": is_outlier.sum(), "outliers (%)": round(is_outlier.mean() * 100, 1),
        "acceptance rate of outliers (%)": round(train.loc[is_outlier, TARGET].mean() * 100, 1),
    })
print(pd.DataFrame(outlier_rows).to_string(index=False))
print(f"(acceptance rate of all customers: {overall_rate:.1f}%)")
print("\nNegative Experience in the training set:", (train["Experience"] < 0).sum(), "rows")
print("Mortgage = 0 (no mortgage):", (train["Mortgage"] == 0).sum(), "rows")
