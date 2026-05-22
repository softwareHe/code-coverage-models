import xml.etree.ElementTree as ET
import ast
import os
import pandas as pd

XML_FOLDER = "../xml_coverage"
TRAIN_OUTPUT = "../dataset/train_django_flask.csv"
TEST_OUTPUT = "../dataset/test_sqlalchemy.csv"

TRAIN_PROJECTS = {"django", "flask"}
TEST_PROJECT = "sqlalchemy"

train_rows = []
test_rows = []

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
        "num_functions": sum(isinstance(n, ast.FunctionDef) for n in ast.walk(tree)),
        "num_classes": sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree)),
        "num_imports": sum(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree)),
        "num_conditionals": sum(isinstance(n, ast.If) for n in ast.walk(tree)),
        "num_loops": sum(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree)),
        "num_try_except": sum(isinstance(n, ast.Try) for n in ast.walk(tree)),
    }

def process_xml(xml_file):
    project = xml_file.replace("_coverage.xml", "")
    tree = ET.parse(os.path.join(XML_FOLDER, xml_file))
    root = tree.getroot()

    rows = []

    for cls in root.iter("class"):
        file_path = cls.attrib.get("filename")
        if not file_path or not file_path.endswith(".py"):
            continue

        lines = cls.find("lines").findall("line")

        lines_valid = len(lines)
        lines_covered = sum(1 for l in lines if int(l.attrib.get("hits", 0)) > 0)

        branches_valid = sum(1 for l in lines if "branch" in l.attrib)
        branches_covered = sum(
            1 for l in lines
            if "branch" in l.attrib and int(l.attrib.get("hits", 0)) > 0
        )

        ast_features = extract_ast_features(file_path)

        rows.append({
            "project": project,
            "file_path": file_path,
            "path_depth": file_path.count(os.sep),

            "lines_valid": lines_valid,
            "lines_covered": lines_covered,
            "line_rate": lines_covered / lines_valid if lines_valid else 0,

            "branches_valid": branches_valid,
            "branches_covered": branches_covered,
            "branch_rate": branches_covered / branches_valid if branches_valid else 0,

            "coverage_density": lines_covered / max(lines_valid, 1),
            "branch_to_line_ratio": branches_valid / max(lines_valid, 1),

            **ast_features
        })

    return project, rows

for xml in os.listdir(XML_FOLDER):
    if not xml.endswith(".xml"):
        continue

    project, rows = process_xml(xml)

    if project in TRAIN_PROJECTS:
        train_rows.extend(rows)
    elif project == TEST_PROJECT:
        test_rows.extend(rows)

train_df = pd.DataFrame(train_rows)
test_df = pd.DataFrame(test_rows)

# 🔒 Ensure same column order
test_df = test_df[train_df.columns]

train_df.to_csv(TRAIN_OUTPUT, index=False)
test_df.to_csv(TEST_OUTPUT, index=False)

print("✅ Training CSV:", TRAIN_OUTPUT, "samples:", len(train_df))
print("✅ Testing CSV:", TEST_OUTPUT, "samples:", len(test_df))
