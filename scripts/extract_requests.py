import xml.etree.ElementTree as ET
import ast
import os
import pandas as pd

# =========================
# Paths (UPDATE THESE)
# =========================
REQUESTS_XML = r"D:\coverage_ml\xml_coverage\requests_coverage.xml"
REQUESTS_SRC_ROOT = r"D:\cov_ML\requests"   # <-- IMPORTANT
OUTPUT_CSV = r"D:\coverage_ml\dataset\requests_dataset.csv"

# =========================
# AST Feature Extraction
# =========================
def extract_ast_features(py_file):
    try:
        with open(py_file, "r", encoding="utf-8", errors="ignore") as f:
            tree = ast.parse(f.read())
    except Exception as e:
        print(f"⚠️ AST failed for {py_file}: {e}")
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
tree = ET.parse(REQUESTS_XML)
root = tree.getroot()

rows = []

for cls in root.iter("class"):
    file_path = cls.attrib.get("filename")

    if not file_path or not file_path.endswith(".py"):
        continue

    # Normalize separators
    file_path = file_path.replace("/", os.sep).replace("\\", os.sep)

    full_path = os.path.join(REQUESTS_SRC_ROOT, file_path)
    print(f"Checking: {full_path} | Exists: {os.path.isfile(full_path)}")


    lines_node = cls.find("lines")
    if lines_node is None:
        continue

    lines = lines_node.findall("line")

    lines_valid = len(lines)
    lines_covered = sum(1 for l in lines if int(l.attrib.get("hits", 0)) > 0)

    branches_valid = sum(1 for l in lines if "branch" in l.attrib)
    branches_covered = sum(
        1 for l in lines
        if "branch" in l.attrib and int(l.attrib.get("hits", 0)) > 0
    )

    # 🔑 FULL PATH RESOLUTION (CRITICAL FIX)
    full_path = os.path.join(REQUESTS_SRC_ROOT, file_path)

    print(f"Checking: {full_path} | Exists: {os.path.isfile(full_path)}")

    ast_features = extract_ast_features(full_path)

    rows.append({
        "project": "requests",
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

print("✅ Requests dataset generated")
print("📄 Output:", OUTPUT_CSV)
print("📊 Samples:", len(df))
