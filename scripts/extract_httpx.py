import xml.etree.ElementTree as ET
import ast
import os
import pandas as pd
import numpy as np

# =========================
# CONFIG
# =========================
PROJECT_NAME = "httpx"

PROJECT_XML = r"D:\coverage_ml\xml_coverage\httpx_coverage.xml"
PROJECT_SRC_ROOT = r"D:\coverage_ml\repos\httpx"
OUTPUT_CSV = r"D:\coverage_ml\dataset\httpx_dataset.csv"

# =========================
# AST FEATURE EXTRACTION
# =========================
def extract_ast_features(py_file):
    try:
        with open(py_file, "r", encoding="utf-8", errors="ignore") as f:
            tree = ast.parse(f.read())
    except Exception:
        return {
            "num_functions": 0,
            "num_classes": 0,
            "num_imports": 0,
            "num_conditionals": 0,
            "num_loops": 0,
            "num_try_except": 0,
        }

    return {
        "num_functions": sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree)),
        "num_classes": sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree)),
        "num_imports": sum(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree)),
        "num_conditionals": sum(isinstance(n, ast.If) for n in ast.walk(tree)),
        "num_loops": sum(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree)),
        "num_try_except": sum(isinstance(n, ast.Try) for n in ast.walk(tree)),
    }

# =========================
# PATH FIXER
# =========================
def resolve_path(file_path):
    file_path = file_path.replace("/", os.sep)

    # Case 1: repo root
    p1 = os.path.join(PROJECT_SRC_ROOT, file_path)
    if os.path.isfile(p1):
        return p1

    # Case 2: nested module (httpx/httpx/)
    p2 = os.path.join(PROJECT_SRC_ROOT, PROJECT_NAME, file_path)
    if os.path.isfile(p2):
        return p2

    return None

# =========================
# LOAD XML
# =========================
tree = ET.parse(PROJECT_XML)
root = tree.getroot()

rows = []
seen_files = set()

# =========================
# PARSE COVERED FILES
# =========================
for cls in root.iter("class"):
    file_path = cls.attrib.get("filename")

    if not file_path or not file_path.endswith(".py"):
        continue

    if "tests" in file_path:
        continue

    full_path = resolve_path(file_path)
    if full_path is None:
        continue

    rel_path = os.path.relpath(full_path, PROJECT_SRC_ROOT)

    seen_files.add(rel_path)

    lines_node = cls.find("lines")
    lines = lines_node.findall("line") if lines_node is not None else []

    if len(lines) == 0:
        continue

    lines_valid = len(lines)
    lines_covered = sum(int(l.attrib.get("hits", 0)) > 0 for l in lines)

    branches_valid = sum("branch" in l.attrib for l in lines)
    branches_covered = sum(
        ("branch" in l.attrib) and int(l.attrib.get("hits", 0)) > 0
        for l in lines
    )

    ast_features = extract_ast_features(full_path)

    safe_loc = max(lines_valid, 1)
    safe_funcs = max(ast_features["num_functions"], 1)

    cyclomatic_proxy = (
        ast_features["num_conditionals"]
        + ast_features["num_loops"]
        + ast_features["num_try_except"]
        + 1
    )

    rows.append({
        "project": PROJECT_NAME,
        "file_path": rel_path,
        "path_depth": rel_path.count(os.sep),

        "lines_valid": lines_valid,
        "lines_covered": lines_covered,
        "line_rate": lines_covered / safe_loc,

        "branches_valid": branches_valid,
        "branches_covered": branches_covered,
        "branch_rate": branches_covered / max(branches_valid, 1),

        "coverage_density": lines_covered / safe_loc,
        "branch_to_line_ratio": branches_valid / safe_loc,

        **ast_features,

        "log_loc": np.log1p(lines_valid),
        "avg_function_size": lines_valid / safe_funcs,
        "classes_per_loc": ast_features["num_classes"] / safe_loc,
        "control_flow_density": (
            ast_features["num_conditionals"] + ast_features["num_loops"]
        ) / safe_loc,
        "exception_density": ast_features["num_try_except"] / safe_loc,
        "imports_per_function": ast_features["num_imports"] / safe_funcs,

        "complexity_per_loc": cyclomatic_proxy / safe_loc,
        "complexity_per_function": cyclomatic_proxy / safe_funcs,
    })

# =========================
# ADD MISSING FILES
# =========================
added_missing = 0

for root_dir, _, files in os.walk(os.path.join(PROJECT_SRC_ROOT, PROJECT_NAME)):
    for file in files:
        if not file.endswith(".py"):
            continue

        full_path = os.path.join(root_dir, file)
        rel_path = os.path.relpath(full_path, PROJECT_SRC_ROOT)

        if "tests" in rel_path:
            continue

        if rel_path in seen_files:
            continue

        ast_features = extract_ast_features(full_path)

        try:
            with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                lines_valid = len(f.readlines())
        except:
            lines_valid = 0

        if lines_valid < 5:
            continue

        safe_loc = max(lines_valid, 1)
        safe_funcs = max(ast_features["num_functions"], 1)

        cyclomatic_proxy = (
            ast_features["num_conditionals"]
            + ast_features["num_loops"]
            + ast_features["num_try_except"]
            + 1
        )

        rows.append({
            "project": PROJECT_NAME,
            "file_path": rel_path,
            "path_depth": rel_path.count(os.sep),

            "lines_valid": lines_valid,
            "lines_covered": 0,
            "line_rate": 0.0,

            "branches_valid": 0,
            "branches_covered": 0,
            "branch_rate": 0.0,

            "coverage_density": 0.0,
            "branch_to_line_ratio": 0.0,

            **ast_features,

            "log_loc": np.log1p(lines_valid),
            "avg_function_size": lines_valid / safe_funcs,
            "classes_per_loc": ast_features["num_classes"] / safe_loc,
            "control_flow_density": (
                ast_features["num_conditionals"] + ast_features["num_loops"]
            ) / safe_loc,
            "exception_density": ast_features["num_try_except"] / safe_loc,
            "imports_per_function": ast_features["num_imports"] / safe_funcs,

            "complexity_per_loc": cyclomatic_proxy / safe_loc,
            "complexity_per_function": cyclomatic_proxy / safe_funcs,
        })

        added_missing += 1

print(f"✅ Added missing files: {added_missing}")

# =========================
# FINAL DATAFRAME
# =========================
df = pd.DataFrame(rows)

if df.empty:
    raise ValueError("❌ No data extracted — check paths.")

df = df[df["lines_valid"] >= 5]

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(0, inplace=True)

df["coverage_rank"] = df.groupby("project")["line_rate"].rank(pct=True)

# =========================
# SAVE
# =========================
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
df.to_csv(OUTPUT_CSV, index=False)

print("\n✅ DATASET GENERATED SUCCESSFULLY")
print("📄 Output:", OUTPUT_CSV)
print("📊 Total samples:", len(df))
print("📊 Avg LOC:", df["lines_valid"].mean())
print("📊 Non-zero branch files:", (df["branches_valid"] > 0).sum())