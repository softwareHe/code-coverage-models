import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

# ----------------------------
# Load dataset (update paths)
# ----------------------------
df_django = pd.read_csv(r'D:\coverage_ml\dataset\django_dataset.csv')
df_requests = pd.read_csv(r'D:\coverage_ml\dataset\requests_dataset.csv')
df_flask = pd.read_csv(r'D:\coverage_ml\dataset\flask_dataset.csv')
df_sqlalchemy = pd.read_csv(r'D:\coverage_ml\dataset\sqlalchemy_dataset.csv')

# Combine training data
train_df = pd.concat([df_django, df_requests, df_flask, df_sqlalchemy], ignore_index=True)

# ----------------------------
# Features and target
# ----------------------------
features = [
    'path_depth',
    'branch_to_line_ratio',
    'num_imports',
    'num_conditionals',
    'num_loops',
    'num_try_except'
]
target_col = 'line_rate'

# ----------------------------
# Basic stats and missing values
# ----------------------------
print("Basic feature statistics:\n")
print(train_df[features].describe())

print("\nMissing values per feature:\n")
print(train_df[features].isnull().sum())

# ----------------------------
# Visualize feature distributions
# ----------------------------
for feature in features:
    plt.figure(figsize=(6,3))
    plt.hist(train_df[feature], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Frequency')
    plt.grid(axis='y')
    plt.show()

# ----------------------------
# Correlation matrix with target
# ----------------------------
corr_matrix = train_df[features + [target_col]].corr()
plt.figure(figsize=(10,8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Feature Correlation Matrix')
plt.show()

# ----------------------------
# Train a simple XGBoost model for feature importance
# ----------------------------
X = train_df[features]
y = train_df[target_col]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Feature importance
importances = model.feature_importances_
importance_df = pd.DataFrame({'Feature': features, 'Importance': importances})
importance_df = importance_df.sort_values(by='Importance', ascending=True)

plt.figure(figsize=(8,5))
plt.barh(importance_df['Feature'], importance_df['Importance'], color='mediumseagreen')
plt.xlabel('Feature Importance')
plt.title('XGBoost Feature Importances')
plt.show()

print("\nFeature importances:")
print(importance_df)

# ----------------------------
# Optional: SHAP explainability (requires shap package)
# ----------------------------
try:
    import shap
    explainer = shap.Explainer(model)
    shap_values = explainer(X_train)

    shap.summary_plot(shap_values, X_train, feature_names=features)
except ImportError:
    print("\nInstall SHAP (`pip install shap`) to see detailed feature explanations.")

