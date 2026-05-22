import xml.etree.ElementTree as ET
import ast
import os
import pandas as pd

PROJECT_NAME = "tornado"
PROJECT_XML = r"D:\coverage_ml\xml_coverage\tornado_coverage.xml"
PROJECT_SRC_ROOT = r"D:\coverage_ml\repos\tornado\tornado"
OUTPUT_CSV = r"D:\coverage_ml\dataset\tornado_dataset.csv"

# =========================
# AST Feature Extraction
# =========================
def extract_ast_features(py_file):
    try:
        with open(py_file, "r", encoding="utf-8", errors="ignore") as f:
            tree = ast.parse(f.read())
    except Exception as e:
        # Fallback to zeros if parsing fails
        return {
            "num_functions": 0,
            "num_classes": 0,
            "num_imports": 0,
            "num_conditionals": 0,
            "num_loops": 0,
            "num_try_except": 0,
        }

    return {
        "num_functions": sum(isinstance(n, ast.FunctionDef) for n in ast.walk(tree)),
        "num_classes": sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree)),
        "num_imports": sum(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree)),
        "num_conditionals": sum(isinstance(n, ast.If) for n in ast.walk(tree)),
        "num_loops": sum(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree)),
        "num_try_except": sum(isinstance(n, ast.Try) for n in ast.walk(tree)),
    }

# =========================
# XML Processing
# =========================
tree = ET.parse(PROJECT_XML)
root = tree.getroot()
rows = []

# First, try <class> nodes
for cls in root.iter("class"):
    file_path = cls.attrib.get("filename")
    if not file_path or not file_path.endswith(".py"):
        continue

    file_path = file_path.replace("/", os.sep)
    full_path = os.path.join(PROJECT_SRC_ROOT, file_path)
    if not os.path.isfile(full_path):
        continue

    lines_node = cls.find("lines")
    lines = lines_node.findall("line") if lines_node is not None else []

    lines_valid = len(lines)
    lines_covered = sum(1 for l in lines if int(l.attrib.get("hits", 0)) > 0)

    branches_valid = sum(1 for l in lines if "branch" in l.attrib)
    branches_covered = sum(
        1 for l in lines if "branch" in l.attrib and int(l.attrib.get("hits", 0)) > 0
    )

    ast_features = extract_ast_features(full_path)

    rows.append({
        "project": PROJECT_NAME,
        "file_path": file_path,
        "path_depth": file_path.count(os.sep),
        "lines_valid": lines_valid,
        "lines_covered": lines_covered,
        "line_rate": lines_covered / lines_valid if lines_valid else 0.0,
        "branches_valid": branches_valid,
        "branches_covered": branches_covered,
        "branch_rate": branches_covered / branches_valid if branches_valid else 0.0,
        "coverage_density": lines_covered / max(lines_valid, 1),
        "branch_to_line_ratio": branches_valid / max(lines_valid, 1),
        **ast_features
    })

# Optional: include <file> nodes that were missed
for f in root.iter("file"):
    file_path = f.attrib.get("name")
    if not file_path or not file_path.endswith(".py"):
        continue

    file_path = file_path.replace("/", os.sep)
    full_path = os.path.join(PROJECT_SRC_ROOT, file_path)
    if not os.path.isfile(full_path):
        continue

    # Skip if already added
    if any(r["file_path"] == file_path for r in rows):
        continue

    lines_node = f.find("lines")
    lines = lines_node.findall("line") if lines_node is not None else []

    lines_valid = len(lines)
    lines_covered = sum(1 for l in lines if int(l.attrib.get("hits", 0)) > 0)

    branches_valid = sum(1 for l in lines if "branch" in l.attrib)
    branches_covered = sum(
        1 for l in lines if "branch" in l.attrib and int(l.attrib.get("hits", 0)) > 0
    )

    ast_features = extract_ast_features(full_path)

    rows.append({
        "project": PROJECT_NAME,
        "file_path": file_path,
        "path_depth": file_path.count(os.sep),
        "lines_valid": lines_valid,
        "lines_covered": lines_covered,
        "line_rate": lines_covered / lines_valid if lines_valid else 0.0,
        "branches_valid": branches_valid,
        "branches_covered": branches_covered,
        "branch_rate": branches_covered / branches_valid if branches_valid else 0.0,
        "coverage_density": lines_covered / max(lines_valid, 1),
        "branch_to_line_ratio": branches_valid / max(lines_valid, 1),
        **ast_features
    })

# =========================
# Save CSV
# =========================
df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
df.to_csv(OUTPUT_CSV, index=False)

print(f"✅ {PROJECT_NAME} dataset generated")
print("📄 Output:", OUTPUT_CSV)
print("📊 Samples:", len(df))