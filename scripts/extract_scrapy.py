import xml.etree.ElementTree as ET
import ast
import os
import pandas as pd

# -----------------------------
# Paths (update to your real paths)
# -----------------------------
SCRAPY_XML = r"D:\coverage_ml\xml_coverage\scrapy_coverage.xml"
SCRAPY_SRC_ROOT = r"D:\coverage_ml\repos\scrapy"
OUTPUT_CSV = r"D:\coverage_ml\dataset\scrapy_dataset.csv"

# -----------------------------
# AST Feature Extraction
# -----------------------------
def extract_ast_features(py_file):
    try:
        with open(py_file, "r", encoding="utf-8", errors="ignore") as f:
            tree = ast.parse(f.read())
    except Exception:
        # Return zeros if file not found or parse fails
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

# -----------------------------
# Coverage XML Processing
# -----------------------------
def process_scrapy_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    rows = []

    for cls in root.iter("class"):
        file_path = cls.attrib.get("filename")
        if not file_path or not file_path.endswith(".py"):
            continue

        # Normalize path separators for current OS
        file_path = file_path.replace('/', os.sep).replace('\\', os.sep)

        lines_elem = cls.find("lines")
        if lines_elem is None:
            continue

        lines = lines_elem.findall("line")

        lines_valid = len(lines)
        lines_covered = sum(1 for l in lines if int(l.attrib.get("hits", 0)) > 0)

        branches_valid = sum(1 for l in lines if "branch" in l.attrib)
        branches_covered = sum(
            1 for l in lines if "branch" in l.attrib and int(l.attrib.get("hits", 0)) > 0
        )

        full_path = os.path.join(SCRAPY_SRC_ROOT, file_path)

        # Debug print to check if source file exists
        print(f"Checking source file: {full_path} Exists: {os.path.isfile(full_path)}")

        ast_features = extract_ast_features(full_path)

        rows.append({
            "project": "scrapy",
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

    return rows

# -----------------------------
# Run Extraction
# -----------------------------
scrapy_rows = process_scrapy_xml(SCRAPY_XML)
scrapy_df = pd.DataFrame(scrapy_rows)

# Ensure output directory exists
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

scrapy_df.to_csv(OUTPUT_CSV, index=False)

print("✅ Scrapy dataset generated")
print("📄 Output:", OUTPUT_CSV)
print("📊 Samples:", len(scrapy_df))
