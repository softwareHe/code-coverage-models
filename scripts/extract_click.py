import xml.etree.ElementTree as ET
import ast
import os
import pandas as pd
import numpy as np

# =========================
# CONFIG
# =========================
PROJECT_NAME = "click"

PROJECT_XML = r"D:\coverage_ml\xml_coverage\click_coverage.xml"
PROJECT_SRC_ROOT = r"D:\coverage_ml\repos\click\src"
OUTPUT_CSV = r"D:\coverage_ml\dataset\click_dataset.csv"


# =========================
# AST FEATURES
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
# SMART PATH RESOLUTION
# =========================
def resolve_path(file_path):
    file_path = file_path.replace("/", os.sep)

    candidates = [
        os.path.join(PROJECT_SRC_ROOT, file_path),
        os.path.join(PROJECT_SRC_ROOT, "src", file_path),
        os.path.join(PROJECT_SRC_ROOT, "src", PROJECT_NAME, file_path),
        os.path.join(PROJECT_SRC_ROOT, PROJECT_NAME, file_path),
    ]

    for c in candidates:
        if os.path.isfile(c):
            return c

    return None


# =========================
# COVERAGE PARSER (CORE FIX)
# =========================
def extract_from_node(node, file_path, full_path):
    lines_node = node.find("lines")
    lines = lines_node.findall("line") if lines_node is not None else []

    if not lines:
        return None

    lines_valid = len(lines)
    lines_covered = sum(int(l.attrib.get("hits", 0)) > 0 for l in lines)

    branches_valid = 0
    branches_covered = 0

    for l in lines:
        if "branch" in l.attrib:
            branches_valid += 1
            if int(l.attrib.get("hits", 0)) > 0:
                branches_covered += 1

    ast_features = extract_ast_features(full_path)

    safe_loc = max(lines_valid, 1)
    safe_funcs = max(ast_features["num_functions"], 1)

    cyclomatic = (
        ast_features["num_conditionals"]
        + ast_features["num_loops"]
        + ast_features["num_try_except"]
        + 1
    )

    return {
        "file_path": file_path,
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

        "complexity_per_loc": cyclomatic / safe_loc,
        "complexity_per_function": cyclomatic / safe_funcs,
    }


# =========================
# LOAD XML
# =========================
tree = ET.parse(PROJECT_XML)
root = tree.getroot()

rows = []
seen = set()

missing_files = 0
parsed_nodes = 0


# =========================
# PASS 1: <class>
# =========================
for node in root.iter("class"):
    file_path = node.attrib.get("filename")

    if not file_path or not file_path.endswith(".py"):
        continue
    if "test" in file_path.lower():
        continue

    full_path = resolve_path(file_path)
    if not full_path:
        missing_files += 1
        continue

    if file_path in seen:
        continue

    row = extract_from_node(node, file_path, full_path)
    if row:
        rows.append(row)
        seen.add(file_path)
        parsed_nodes += 1


# =========================
# PASS 2: <file> fallback (IMPORTANT FIX)
# =========================
for node in root.iter("file"):
    file_path = node.attrib.get("name")

    if not file_path or not file_path.endswith(".py"):
        continue
    if "test" in file_path.lower():
        continue

    full_path = resolve_path(file_path)
    if not full_path:
        missing_files += 1
        continue

    if file_path in seen:
        continue

    row = extract_from_node(node, file_path, full_path)
    if row:
        rows.append(row)
        seen.add(file_path)
        parsed_nodes += 1


# =========================
# DATAFRAME BUILD
# =========================
df = pd.DataFrame(rows)

if df.empty:
    raise ValueError("No data extracted — check paths or XML structure.")

# DO NOT OVER-FILTER (major issue in your earlier runs)
df = df[df["lines_valid"] >= 1]

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(0, inplace=True)

df["coverage_rank"] = df.groupby("file_path")["line_rate"].rank(pct=True)


# =========================
# SAVE
# =========================
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
df.to_csv(OUTPUT_CSV, index=False)


# =========================
# DEBUG REPORT
# =========================
print("\n✅ DATASET GENERATED (IMPROVED PIPELINE)")
print("📄 Output:", OUTPUT_CSV)
print("📊 Samples:", len(df))
print("📊 Avg LOC:", df["lines_valid"].mean())
print("📊 Branch coverage files:", (df["branches_valid"] > 0).sum())
print("⚠️ Missing files in XML:", missing_files)
print("📦 Parsed nodes:", parsed_nodes)