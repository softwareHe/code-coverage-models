import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import ndcg_score

from scipy.stats import spearmanr, kendalltau

import matplotlib
matplotlib.use("Agg")  # prevents Tkinter/main thread issues
import matplotlib.pyplot as plt


# ==========================================
# LOAD DATASETS
# ==========================================
datasets = {
    "django": r"D:\coverage_ml\dataset\django_dataset.csv",
    "flask": r"D:\coverage_ml\dataset\flask_dataset.csv",
    "pytest": r"D:\coverage_ml\dataset\pytest_dataset.csv",
    "scrapy": r"D:\coverage_ml\dataset\scrapy_dataset.csv",
    "tornado": r"D:\coverage_ml\dataset\tornado_dataset.csv",
}

dfs = []
for name, path in datasets.items():
    df = pd.read_csv(path)
    df["project"] = name
    dfs.append(df)

all_df = pd.concat(dfs, ignore_index=True)

# Remove very small files
all_df = all_df[all_df["lines_valid"] >= 5]

# ==========================================
# SAFE DIVISORS
# ==========================================
safe_loc = all_df["lines_valid"].replace(0, 1)
safe_funcs = all_df["num_functions"].replace(0, 1)

# ==========================================
# FEATURE ENGINEERING
# ==========================================
all_df["cyclomatic_proxy"] = (
    all_df["num_conditionals"] +
    all_df["num_loops"] +
    all_df["num_try_except"] + 1
)

all_df["functions_per_loc"] = all_df["num_functions"] / safe_loc
all_df["conditionals_per_loc"] = all_df["num_conditionals"] / safe_loc
all_df["loops_per_loc"] = all_df["num_loops"] / safe_loc
all_df["imports_per_loc"] = all_df["num_imports"] / safe_loc

all_df["complexity_per_loc"] = all_df["cyclomatic_proxy"] / safe_loc
all_df["complexity_per_function"] = all_df["cyclomatic_proxy"] / safe_funcs

all_df["log_loc"] = np.log1p(all_df["lines_valid"]) 

all_df["avg_function_size"] = all_df["lines_valid"] / safe_funcs

all_df["classes_per_loc"] = all_df["num_classes"] / safe_loc

all_df["control_flow_density"] = (
    all_df["num_conditionals"] + all_df["num_loops"]
) / safe_loc

all_df["exception_density"] = all_df["num_try_except"] / safe_loc

all_df["imports_per_function"] = all_df["num_imports"] / safe_funcs

# Cleanup
all_df.replace([np.inf, -np.inf], np.nan, inplace=True)
all_df.fillna(0, inplace=True)

# ==========================================
# TARGET
# ==========================================
all_df["coverage_rank"] = (
    all_df.groupby("project")["line_rate"].rank(pct=True)
)

features = [
    "path_depth",
    "branch_to_line_ratio",
    "functions_per_loc",
    "conditionals_per_loc",
    "loops_per_loc",
    "imports_per_loc",
    "complexity_per_loc",
    "complexity_per_function",
    "log_loc",
    "avg_function_size",
    "classes_per_loc",
    "control_flow_density",
    "exception_density",
    "imports_per_function"
]

X_all = all_df[features]
y_all = all_df["coverage_rank"]
groups = all_df["project"]


# ==========================================
# SAFE METRICS
# ==========================================
def safe_spearmanr(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return spearmanr(x, y).correlation


def safe_kendalltau(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return kendalltau(x, y).correlation


def safe_ndcg(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan
    return ndcg_score([y_true], [y_pred])


# ==========================================
# PLOT FUNCTION (SAVED NOT SHOWN)
# ==========================================
def plot_ranks(y_true_rank, y_pred_score, dataset_name):

    pred_rank = pd.Series(y_pred_score).rank(pct=True)

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true_rank, pred_rank, alpha=0.6)
    plt.plot([0, 1], [0, 1], "r--", linewidth=2)

    plt.xlabel("Actual Coverage Rank")
    plt.ylabel("Predicted Coverage Rank")
    plt.title(f"Random Forest Rank Prediction – {dataset_name}")
    plt.grid(True)

    plt.savefig(f"{dataset_name}_rank_plot.png")
    plt.close()


# ==========================================
# LOPO CV
# ==========================================
gkf = GroupKFold(n_splits=len(datasets))

results = {}
feature_tracking = {}

for train_idx, test_idx in gkf.split(X_all, y_all, groups):

    X_train = X_all.iloc[train_idx].copy()
    X_test = X_all.iloc[test_idx].copy()

    y_train = y_all.iloc[train_idx]
    y_test = y_all.iloc[test_idx]

    test_project = groups.iloc[test_idx].iloc[0]

    print("\n===================================")
    print(f"Testing on: {test_project}")
    print("===================================")

    # Standardization
    mean = X_train.mean()
    std = X_train.std() + 1e-8

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    # ==========================================
    # BASE MODEL (REDUCED COMPLEXITY)
    # ==========================================
    base_rf = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=4
    )

    param_grid = {
        "n_estimators": [200, 300, 400],
        "max_depth": [5, 8, 12, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4, 6],
        "max_features": ["sqrt", "log2", 0.7, None],
        "bootstrap": [True]
    }

    tuner = RandomizedSearchCV(
        estimator=base_rf,
        param_distributions=param_grid,
        n_iter=10,              # reduced for stability
        scoring="neg_mean_squared_error",
        cv=3,
        random_state=42,
        n_jobs=4
    )

    tuner.fit(X_train, y_train)

    best_rf = tuner.best_estimator_

    print("\nBest Parameters:")
    print(tuner.best_params_)

    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================
    importance_df = pd.Series(
        best_rf.feature_importances_,
        index=features
    ).sort_values(ascending=False)

    print("\nFeature Importances:")
    print(importance_df)

    selected_features = importance_df[
        importance_df > importance_df.mean()
    ].index.tolist()

    feature_tracking[test_project] = selected_features

    print("\nSelected Features:")
    print(selected_features)

    # ==========================================
    # FINAL MODEL
    # ==========================================
    final_rf = RandomForestRegressor(
        **tuner.best_params_,
        random_state=42,
        n_jobs=4
    )

    final_rf.fit(X_train[selected_features], y_train)

    y_pred = final_rf.predict(X_test[selected_features])

    # ==========================================
    # METRICS
    # ==========================================
    spearman = safe_spearmanr(y_test, y_pred)
    kendall = safe_kendalltau(y_test, y_pred)
    ndcg = safe_ndcg(y_test.values, y_pred)

    print(f"\nSpearman ρ : {spearman:.4f}")
    print(f"Kendall τ  : {kendall:.4f}")
    print(f"NDCG       : {ndcg:.4f}")

    results[test_project] = {
        "spearman": spearman,
        "kendall": kendall,
        "ndcg": ndcg
    }

    # Plot saved
    plot_ranks(y_test, y_pred, test_project)


# ==========================================
# FINAL SUMMARY
# ==========================================
print("\n===================================")
print("FINAL RESULTS")
print("===================================")

for proj, res in results.items():
    print(f"\n{proj}")
    print(f"Spearman ρ : {res['spearman']:.4f}")
    print(f"Kendall τ  : {res['kendall']:.4f}")
    print(f"NDCG       : {res['ndcg']:.4f}")


# ==========================================
# AVERAGE PERFORMANCE
# ==========================================
print("\n===================================")
print("AVERAGE PERFORMANCE")
print("===================================")

print(f"Avg Spearman ρ : {np.nanmean([r['spearman'] for r in results.values()]):.4f}")
print(f"Avg Kendall τ  : {np.nanmean([r['kendall'] for r in results.values()]):.4f}")
print(f"Avg NDCG       : {np.nanmean([r['ndcg'] for r in results.values()]):.4f}")