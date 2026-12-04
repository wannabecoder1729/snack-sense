
"""
SNACK SENSE - MACHINE LEARNING
Regression + Classification

Input:
    04_Feature_Engineering/snacks_analysis.csv

Output:
    09_Results/*.csv
    09_Results/charts/*.png
    06_Machine_Learning/saved_models/*.joblib

Run from the Snack_Sense project folder:
    python 06_Machine_Learning/ml_models.py
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier
)
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

DATA = "04_Feature_Engineering/snacks_analysis.csv"

RES = "09_Results"
CH = os.path.join(RES, "charts")
MOD = "06_Machine_Learning/saved_models"

for folder in (RES, CH, MOD):
    os.makedirs(folder, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

if not os.path.exists(DATA):
    raise FileNotFoundError(
        f"Dataset not found: {DATA}\n"
        "Run SAS Program 3 first and check the CSV export."
    )

df = pd.read_csv(DATA)

print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)
print("\nAvailable columns:")
print(df.columns.tolist())


# ============================================================
# 3. DATE CONVERSION
# Handles SAS DATE9 dates and standard date formats.
# ============================================================

if "Date" not in df.columns:
    raise ValueError("The dataset does not contain a Date column.")

if pd.api.types.is_numeric_dtype(df["Date"]):
    df["Date"] = pd.to_datetime(
        df["Date"],
        unit="D",
        origin="1960-01-01",
        errors="coerce"
    )
else:
    original_date = df["Date"].copy()

    parsed_date = pd.to_datetime(
        original_date,
        format="%d%b%Y",
        errors="coerce"
    )

    remaining = parsed_date.isna()

    parsed_date.loc[remaining] = pd.to_datetime(
        original_date.loc[remaining],
        errors="coerce"
    )

    df["Date"] = parsed_date

df = df.dropna(subset=["Date"]).copy()

if df.empty:
    raise ValueError("No valid dates found in the dataset.")


# Derive calendar features from Date to ensure consistency.

df["Month"] = df["Date"].dt.month
df["Weekday"] = ((df["Date"].dt.dayofweek + 1) % 7) + 1
df["Weekend"] = df["Weekday"].isin([1, 7]).astype(int)


# ============================================================
# 4. VALIDATE REQUIRED COLUMNS
# ============================================================

required = [
    "Product",
    "Price",
    "Advertised",
    "Holiday",
    "QtySold_Model",
    "Sales_Category"
]

missing_columns = [col for col in required if col not in df.columns]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}\n"
        "Check the SAS feature engineering export."
    )

df["QtySold_Model"] = pd.to_numeric(
    df["QtySold_Model"], errors="coerce"
)

df["Price"] = pd.to_numeric(
    df["Price"], errors="coerce"
)

df["Advertised"] = pd.to_numeric(
    df["Advertised"], errors="coerce"
)

df["Holiday"] = pd.to_numeric(
    df["Holiday"], errors="coerce"
)

df["Sales_Category"] = (
    df["Sales_Category"].astype("string").str.strip()
)

df["Product"] = df["Product"].astype("string").str.strip()

print("\nDate range:")
print(df["Date"].min(), "to", df["Date"].max())


# ============================================================
# 5. CHRONOLOGICAL TRAIN/TEST SPLIT
# All products from the same date stay together.
# ============================================================

dates = np.sort(df["Date"].dropna().unique())

if len(dates) < 2:
    raise ValueError("At least two distinct dates are required.")

split_index = int(len(dates) * 0.80)
split_index = max(1, min(split_index, len(dates) - 1))

cutoff = dates[split_index]

train = df[df["Date"] < cutoff].copy()
test = df[df["Date"] >= cutoff].copy()

if train.empty or test.empty:
    raise ValueError("Train or test dataset is empty.")

print("\nCHRONOLOGICAL DATA SPLIT")
print("-" * 45)

print(
    f"Train: {len(train)} rows | "
    f"{train['Date'].min().date()} to "
    f"{train['Date'].max().date()}"
)

print(
    f"Test : {len(test)} rows | "
    f"{test['Date'].min().date()} to "
    f"{test['Date'].max().date()}"
)

print("Training dates:", train["Date"].nunique())
print("Testing dates :", test["Date"].nunique())


# ============================================================
# 6. FEATURES AND PREPROCESSING
# No target leakage.
# ============================================================

CAT = ["Product", "Month", "Weekday"]

NUM = [
    "Price",
    "Advertised",
    "Holiday",
    "Weekend"
]

FEATS = CAT + NUM

# Categorical preprocessing:
# Fill missing values and apply one-hot encoding.

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Numerical preprocessing:
# Fill missing values using the training-set median.

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])


def make_preprocessor():

    return ColumnTransformer([
        ("cat", cat_pipeline, CAT),
        ("num", num_pipeline, NUM)
    ])


def make_pipeline(model):

    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", model)
    ])


# ============================================================
# 7. REGRESSION
# Target: QtySold_Model
# ============================================================

print("\n" + "=" * 55)
print("REGRESSION MODELS")
print("=" * 55)

reg_train = train.dropna(subset=["QtySold_Model"]).copy()
reg_test = test.dropna(subset=["QtySold_Model"]).copy()

if reg_train.empty or reg_test.empty:
    raise ValueError("Insufficient valid quantity values for regression.")

X_train = reg_train[FEATS]
X_test = reg_test[FEATS]

y_train = reg_train["QtySold_Model"]
y_test = reg_test["QtySold_Model"]


reg_models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        min_samples_leaf=20,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        random_state=42
    )
}


reg_rows = []
reg_predictions = {}
fitted_reg = {}


# ------------------------------------------------------------
# 7A. BASELINE: PRODUCT AVERAGE
# ------------------------------------------------------------

product_mean = reg_train.groupby("Product")[
    "QtySold_Model"
].mean()

global_mean = y_train.mean()

baseline_train = (
    reg_train["Product"].map(product_mean).fillna(global_mean)
)

baseline_test = (
    reg_test["Product"].map(product_mean).fillna(global_mean)
)


reg_rows.append({
    "Model": "Baseline (product mean)",

    "Train_MAE": mean_absolute_error(
        y_train, baseline_train
    ),

    "Test_MAE": mean_absolute_error(
        y_test, baseline_test
    ),

    "Train_RMSE": np.sqrt(
        mean_squared_error(y_train, baseline_train)
    ),

    "Test_RMSE": np.sqrt(
        mean_squared_error(y_test, baseline_test)
    ),

    "Train_R2": r2_score(y_train, baseline_train),

    "Test_R2": r2_score(y_test, baseline_test)
})


# ------------------------------------------------------------
# 7B. TRAIN REGRESSION MODELS
# ------------------------------------------------------------

for name, model in reg_models.items():

    print(f"\nTraining {name}...")

    pipe = make_pipeline(model)

    pipe.fit(X_train, y_train)

    pred_train = np.clip(
        pipe.predict(X_train), 0, None
    )

    pred_test = np.clip(
        pipe.predict(X_test), 0, None
    )

    reg_rows.append({
        "Model": name,

        "Train_MAE": mean_absolute_error(
            y_train, pred_train
        ),

        "Test_MAE": mean_absolute_error(
            y_test, pred_test
        ),

        "Train_RMSE": np.sqrt(
            mean_squared_error(y_train, pred_train)
        ),

        "Test_RMSE": np.sqrt(
            mean_squared_error(y_test, pred_test)
        ),

        "Train_R2": r2_score(
            y_train, pred_train
        ),

        "Test_R2": r2_score(
            y_test, pred_test
        )
    })

    fitted_reg[name] = pipe
    reg_predictions[name] = pred_test

    filename = name.replace(" ", "_")

    joblib.dump(
        pipe,
        os.path.join(MOD, f"reg_{filename}.joblib")
    )


# ------------------------------------------------------------
# 7C. REGRESSION MODEL COMPARISON
# ------------------------------------------------------------

reg_res = pd.DataFrame(reg_rows).round(3)

reg_res.to_csv(
    os.path.join(RES, "regression_comparison.csv"),
    index=False
)

print("\nREGRESSION RESULTS")
print(reg_res.to_string(index=False))


best_reg = (
    reg_res[
        reg_res["Model"] != "Baseline (product mean)"
    ]
    .sort_values("Test_RMSE")
    .iloc[0]["Model"]
)

print("\nBest regression model by test RMSE:", best_reg)


# ============================================================
# 8. REGRESSION VISUALIZATIONS
# ============================================================

best_predictions = reg_predictions[best_reg]

# Actual vs predicted and residual distribution.

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

ax[0].scatter(
    y_test,
    best_predictions,
    s=6,
    alpha=0.35
)

maximum = max(y_test.max(), best_predictions.max())

ax[0].plot(
    [0, maximum],
    [0, maximum],
    "r--"
)

ax[0].set(
    title=f"Actual vs Predicted - {best_reg}",
    xlabel="Actual Quantity",
    ylabel="Predicted Quantity"
)


residuals = y_test.to_numpy() - best_predictions

ax[1].hist(residuals, bins=60)

ax[1].set(
    title="Residual Distribution",
    xlabel="Actual - Predicted",
    ylabel="Frequency"
)

plt.tight_layout()

plt.savefig(
    os.path.join(CH, "reg_actual_vs_predicted.png"),
    dpi=130
)

plt.close()


# Daily total actual vs predicted.

daily = pd.DataFrame({
    "Date": reg_test["Date"].to_numpy(),
    "Actual": y_test.to_numpy(),
    "Predicted": best_predictions
})

daily = daily.groupby("Date")[
    ["Actual", "Predicted"]
].sum()

ax = daily.plot(
    figsize=(11, 4),
    title=f"Daily Actual vs Predicted Quantity - {best_reg}"
)

ax.set_ylabel("Total Units")

plt.tight_layout()

plt.savefig(
    os.path.join(CH, "reg_daily_total.png"),
    dpi=130
)

plt.close()


# ============================================================
# 9. CLASSIFICATION
# Target: Sales_Category
# ============================================================

print("\n" + "=" * 55)
print("CLASSIFICATION MODELS")
print("=" * 55)

ORDER = ["No Sales", "Low", "Medium", "High"]

clf_train = train[
    train["Sales_Category"].isin(ORDER)
].copy()

clf_test = test[
    test["Sales_Category"].isin(ORDER)
].copy()

if clf_train.empty or clf_test.empty:
    raise ValueError("Insufficient valid classification records.")

Xc_train = clf_train[FEATS]
Xc_test = clf_test[FEATS]

yc_train = clf_train["Sales_Category"].astype(str)
yc_test = clf_test["Sales_Category"].astype(str)

print("\nTraining class distribution (%)")

print(
    (yc_train.value_counts(normalize=True) * 100)
    .round(1)
    .reindex(ORDER)
)


clf_models = {
    "Majority-class baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    )
}


clf_rows = []
clf_predictions = {}
fitted_clf = {}


# ------------------------------------------------------------
# 9A. TRAIN CLASSIFICATION MODELS
# ------------------------------------------------------------

for name, model in clf_models.items():

    print(f"\nTraining {name}...")

    pipe = make_pipeline(model)

    pipe.fit(Xc_train, yc_train)

    pred_train = pipe.predict(Xc_train)
    pred_test = pipe.predict(Xc_test)

    clf_rows.append({
        "Model": name,

        "Train_Accuracy": accuracy_score(
            yc_train, pred_train
        ),

        "Test_Accuracy": accuracy_score(
            yc_test, pred_test
        ),

        "Test_Balanced_Accuracy": balanced_accuracy_score(
            yc_test, pred_test
        ),

        "Test_Macro_Precision": precision_score(
            yc_test, pred_test,
            labels=ORDER,
            average="macro",
            zero_division=0
        ),

        "Test_Macro_Recall": recall_score(
            yc_test, pred_test,
            labels=ORDER,
            average="macro",
            zero_division=0
        ),

        "Test_Macro_F1": f1_score(
            yc_test, pred_test,
            labels=ORDER,
            average="macro",
            zero_division=0
        )
    })

    clf_predictions[name] = pred_test
    fitted_clf[name] = pipe

    filename = name.replace(" ", "_")

    joblib.dump(
        pipe,
        os.path.join(MOD, f"clf_{filename}.joblib")
    )


# ============================================================
# 10. CLASSIFICATION MODEL COMPARISON
# ============================================================

clf_res = pd.DataFrame(clf_rows).round(3)

clf_res.to_csv(
    os.path.join(RES, "classification_comparison.csv"),
    index=False
)

print("\nCLASSIFICATION RESULTS")

print(clf_res.to_string(index=False))


# Select the best non-baseline classifier.

best_clf = (
    clf_res[
        clf_res["Model"] != "Majority-class baseline"
    ]
    .sort_values("Test_Macro_F1", ascending=False)
    .iloc[0]["Model"]
)

print("\nBest classifier by test Macro-F1:", best_clf)


# ============================================================
# 11. CLASSIFICATION REPORT
# ============================================================

best_clf_predictions = clf_predictions[best_clf]

report = classification_report(
    yc_test,
    best_clf_predictions,
    labels=ORDER,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report).T.round(3)

report_df.to_csv(
    os.path.join(RES, "classification_per_class.csv")
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        yc_test,
        best_clf_predictions,
        labels=ORDER,
        zero_division=0
    )
)


# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    yc_test,
    best_clf_predictions,
    labels=ORDER
)

pd.DataFrame(
    cm,
    index=ORDER,
    columns=ORDER
).to_csv(
    os.path.join(RES, "confusion_matrix.csv")
)


fig, ax = plt.subplots(figsize=(6, 5))

im = ax.imshow(cm, cmap="Blues")

ax.set(
    xticks=range(len(ORDER)),
    yticks=range(len(ORDER)),
    xticklabels=ORDER,
    yticklabels=ORDER,
    xlabel="Predicted Category",
    ylabel="Actual Category",
    title=f"Confusion Matrix - {best_clf}"
)

for i in range(len(ORDER)):
    for j in range(len(ORDER)):

        ax.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color=(
                "white"
                if cm[i, j] > cm.max() / 2
                else "black"
            )
        )

plt.colorbar(im)

plt.tight_layout()

plt.savefig(
    os.path.join(CH, "clf_confusion_matrix.png"),
    dpi=130
)

plt.close()


# ============================================================
# 13. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

rf = fitted_clf["Random Forest"]

feature_names = (
    rf.named_steps["prep"].get_feature_names_out()
)

importance = pd.Series(
    rf.named_steps["model"].feature_importances_,
    index=feature_names
)

importance.index = [
    name.split("__")[-1]
    for name in importance.index
]

importance = importance.nlargest(15)

importance.sort_values().plot.barh(
    figsize=(8, 5),
    title="Top 15 Feature Importances - Random Forest"
)

plt.xlabel("Feature Importance")

plt.tight_layout()

plt.savefig(
    os.path.join(CH, "clf_feature_importance.png"),
    dpi=130
)

plt.close()

importance.round(4).to_csv(
    os.path.join(RES, "feature_importance.csv")
)


# ============================================================
# 14. REGRESSION MODEL COMPARISON CHART
# ============================================================

reg_res.set_index("Model")[
    ["Test_MAE", "Test_RMSE"]
].plot.bar(
    figsize=(9, 4),
    title="Regression Model Comparison - Test Error",
    rot=20
)

plt.ylabel("Error")

plt.tight_layout()

plt.savefig(
    os.path.join(CH, "reg_comparison.png"),
    dpi=130
)

plt.close()


# ============================================================
# 15. CLASSIFICATION MODEL COMPARISON CHART
# ============================================================

clf_res.set_index("Model")[
    [
        "Test_Accuracy",
        "Test_Balanced_Accuracy",
        "Test_Macro_F1"
    ]
].plot.bar(
    figsize=(9, 4),
    title="Classification Model Comparison",
    rot=15,
    ylim=(0, 1)
)

plt.ylabel("Score")

plt.tight_layout()

plt.savefig(
    os.path.join(CH, "clf_comparison.png"),
    dpi=130
)

plt.close()


# ============================================================
# 16. SAVE RUN INFORMATION
# ============================================================

run_info = {
    "Best_Regression_Model": best_reg,
    "Best_Classification_Model": best_clf,
    "Training_End_Date": str(
        train["Date"].max().date()
    ),
    "Testing_Start_Date": str(
        test["Date"].min().date()
    ),
    "Training_Rows": len(train),
    "Testing_Rows": len(test),
    "Regression_Training_Rows": len(reg_train),
    "Regression_Testing_Rows": len(reg_test),
    "Classification_Training_Rows": len(clf_train),
    "Classification_Testing_Rows": len(clf_test)
}

pd.Series(run_info).to_csv(
    os.path.join(RES, "run_info.csv"),
    header=["Value"]
)


# ============================================================
# 17. COMPLETION
# ============================================================

print("\n" + "=" * 55)
print("SNACK SENSE MACHINE LEARNING COMPLETED")
print("=" * 55)

print("\nBest Regression Model:", best_reg)
print("Best Classification Model:", best_clf)

print("\nResults saved in:", RES)
print("Charts saved in:", CH)
print("Models saved in:", MOD)

print("\nAll tasks completed successfully.")
