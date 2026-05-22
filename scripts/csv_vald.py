import pandas as pd

# Paths to your test CSVs (update if needed)
test_files = {
    'Requests': '../dataset/test_requests.csv',
    'Scrapy': '../dataset/scrapy_dataset.csv'
}

# Features to check
features = [
    'path_depth',
    'num_functions',
    'num_classes',
    'num_imports',
    'num_conditionals',
    'num_loops',
    'num_try_except',
    'branches_valid',
    'branch_to_line_ratio'
]

def validate_csv(file_path, features, dataset_name):
    print(f"\nValidating dataset: {dataset_name}")
    df = pd.read_csv(file_path)

    # Check if all features exist
    missing = [f for f in features if f not in df.columns]
    if missing:
        print(f"  WARNING: Missing columns in {dataset_name}: {missing}")
    
    # Report unique value counts
    for f in features:
        if f in df.columns:
            unique_vals = df[f].nunique()
            print(f"  Feature '{f}': unique values = {unique_vals}")
            if unique_vals <= 1:
                print(f"    --> Constant or single value feature detected!")

    # Basic descriptive stats
    print(f"\n  Descriptive statistics for {dataset_name}:")
    print(df[features].describe().T)

for name, path in test_files.items():
    validate_csv(path, features, name)
