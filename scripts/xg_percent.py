import pandas as pd
import numpy as np
from xgboost import XGBRanker
from sklearn.model_selection import GroupKFold
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import ndcg_score

# =========================
# LOAD DATASETS
# =========================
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

# =========================
# REMOVE SMALL FILES
# =========================
all_df = all_df[all_df["lines_valid"] >= 5]

# =========================
# SAFE DIVISORS
# =========================
safe_loc = all_df["lines_valid"].replace(0, 1)
safe_funcs = all_df["num_functions"].replace(0, 1)

# =========================
# FEATURE ENGINEERING
# =========================
all_df["cyclomatic_proxy"] = (
    all_df["num_conditionals"] +
    all_df["num_loops"] +
    all_df["num_try_except"] + 1
)

all_df["functions_per_loc"] = (
    all_df["num_functions"] / safe_loc
)

all_df["conditionals_per_loc"] = (
    all_df["num_conditionals"] / safe_loc
)

all_df["loops_per_loc"] = (
    all_df["num_loops"] / safe_loc
)

all_df["imports_per_loc"] = (
    all_df["num_imports"] / safe_loc
)

all_df["complexity_per_loc"] = (
    all_df["cyclomatic_proxy"] / safe_loc
)

all_df["complexity_per_function"] = (
    all_df["cyclomatic_proxy"] / safe_funcs
)

all_df["log_loc"] = np.log1p(
    all_df["lines_valid"]
)

all_df["avg_function_size"] = (
    all_df["lines_valid"] / safe_funcs
)

all_df["classes_per_loc"] = (
    all_df["num_classes"] / safe_loc
)

all_df["control_flow_density"] = (
    all_df["num_conditionals"] +
    all_df["num_loops"]
) / safe_loc

all_df["exception_density"] = (
    all_df["num_try_except"] / safe_loc
)

all_df["imports_per_function"] = (
    all_df["num_imports"] / safe_funcs
)

# =========================
# CLEANUP
# =========================
all_df.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)

all_df.fillna(0, inplace=True)

# =========================
# BASE FEATURES
# =========================
base_features = [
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

# =========================
# PERCENTILE FEATURES ONLY
# =========================
for col in base_features:

    all_df[col] = (
        all_df
        .groupby("project")[col]
        .rank(pct=True)
    )

# =========================
# TARGET
# =========================
all_df["coverage_rank"] = (
    all_df.groupby("project")["line_rate"]
    .rank(pct=True)
)

# =========================
# FINAL FEATURES
# =========================
features = base_features

X_all = all_df[features]
y_all = all_df["coverage_rank"]
groups = all_df["project"]

# =========================
# SAFE METRICS
# =========================
def safe_spearmanr(x, y):

    x = np.asarray(x)
    y = np.asarray(y)

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    return spearmanr(x, y).correlation


def safe_kendalltau(x, y):

    x = np.asarray(x)
    y = np.asarray(y)

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    return kendalltau(x, y).correlation


def safe_ndcg(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan

    return ndcg_score([y_true], [y_pred])

# =========================
# PLOTTING
# =========================
def plot_ranks(
    y_true_rank,
    y_pred_score,
    dataset_name
):

    pred_rank = (
        pd.Series(y_pred_score)
        .rank(pct=True)
    )

    plt.figure(figsize=(6, 6))

    plt.scatter(
        y_true_rank,
        pred_rank,
        alpha=0.6
    )

    plt.plot(
        [0, 1],
        [0, 1],
        "r--",
        linewidth=2
    )

    plt.xlabel("Actual Coverage Rank")
    plt.ylabel("Predicted Coverage Rank")

    plt.title(
        f"Percentile XGBoost – {dataset_name}"
    )

    plt.grid(True)
    plt.show()

# =========================
# LOPO CV
# =========================
gkf = GroupKFold(
    n_splits=len(datasets)
)

results = {}
plot_data = {}

for train_idx, test_idx in gkf.split(
    X_all,
    y_all,
    groups
):

    X_train = X_all.iloc[train_idx].copy()
    X_test = X_all.iloc[test_idx].copy()

    y_train = y_all.iloc[train_idx]
    y_test = y_all.iloc[test_idx]

    test_project = (
        groups.iloc[test_idx]
        .iloc[0]
    )

    # =========================
    # NORMALIZATION
    # =========================
    train_mean = X_train.mean()
    train_std = X_train.std() + 1e-8

    X_train = (
        X_train - train_mean
    ) / train_std

    X_test = (
        X_test - train_mean
    ) / train_std

    # =========================
    # GROUPS
    # =========================
    group_train = (
        y_train
        .groupby(groups.iloc[train_idx])
        .size()
        .tolist()
    )

    print(
        f"\nTraining on all projects except: "
        f"{test_project}"
    )

    # =========================
    # MODEL
    # =========================
    model = XGBRanker(

        objective="rank:pairwise",

        n_estimators=700,
        learning_rate=0.02,

        max_depth=3,
        min_child_weight=5,

        gamma=0.15,

        subsample=0.7,
        colsample_bytree=0.7,

        reg_alpha=0.2,
        reg_lambda=2.0,

        random_state=42,
        n_jobs=-1,
        verbosity=0
    )

    model.fit(
        X_train,
        y_train,
        group=group_train
    )

    # =========================
    # PREDICTIONS
    # =========================
    y_pred = model.predict(X_test)

    # =========================
    # METRICS
    # =========================
    spearman = safe_spearmanr(
        y_test,
        y_pred
    )

    kendall = safe_kendalltau(
        y_test,
        y_pred
    )

    ndcg = safe_ndcg(
        y_test.values,
        y_pred
    )

    print(f"Spearman ρ: {spearman:.4f}")
    print(f"Kendall τ : {kendall:.4f}")
    print(f"NDCG      : {ndcg:.4f}")

    results[test_project] = {
        "spearman": spearman,
        "kendall": kendall,
        "ndcg": ndcg
    }

    plot_data[test_project] = {
        "y_true": y_test.copy(),
        "y_pred": y_pred.copy()
    }

# =========================
# PLOTS
# =========================
for project, data in plot_data.items():

    plot_ranks(
        data["y_true"],
        data["y_pred"],
        project
    )

# =========================
# AVERAGE RESULTS
# =========================
avg_spearman = np.nanmean(
    [r["spearman"] for r in results.values()]
)

avg_kendall = np.nanmean(
    [r["kendall"] for r in results.values()]
)

avg_ndcg = np.nanmean(
    [r["ndcg"] for r in results.values()]
)

print("\n=== AVERAGE PERFORMANCE ===")

print(f"Avg Spearman ρ : {avg_spearman:.4f}")
print(f"Avg Kendall τ  : {avg_kendall:.4f}")
print(f"Avg NDCG       : {avg_ndcg:.4f}")

# =========================
# FINAL RESULTS
# =========================
print("\n=== FINAL LOPO RESULTS ===")

for proj, res in results.items():

    print(f"\n{proj}")

    print(
        f"Spearman ρ: "
        f"{res['spearman']:.4f}"
    )

    print(
        f"Kendall τ : "
        f"{res['kendall']:.4f}"
    )

    print(
        f"NDCG      : "
        f"{res['ndcg']:.4f}"
    )