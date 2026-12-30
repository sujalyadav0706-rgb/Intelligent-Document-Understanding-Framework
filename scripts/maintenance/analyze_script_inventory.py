from pathlib import Path
import ast
import csv

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs" / "project_inventory" / "script_inventory_detailed.csv"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

EXCLUDED = {
    "create_script_inventory.py",
    "analyze_script_inventory.py",
}


def get_imports(tree):
    imports = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)

        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")

    return sorted(set(imports))


def get_functions(tree):
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def get_classes(tree):
    return [
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    ]


def has_main_guard(tree):
    for node in tree.body:
        if isinstance(node, ast.If):
            condition = ast.dump(node.test)

            if "__name__" in condition and "__main__" in condition:
                return True

    return False


def get_module_description(tree):
    description = ast.get_docstring(tree)

    if description:
        return " ".join(description.split())[:500]

    return "No module-level description"


files = sorted(
    path
    for path in list(ROOT.glob("*.py")) + list((ROOT / "scripts").rglob("*.py"))
    if path.name not in EXCLUDED
    and "__pycache__" not in path.parts
)

rows = []

for path in files:
    try:
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source)

        rows.append({
            "Relative Path": str(path.relative_to(ROOT)),
            "File Name": path.name,
            "Size KB": round(path.stat().st_size / 1024, 2),
            "Lines": len(source.splitlines()),
            "Description": get_module_description(tree),
            "Functions": "; ".join(get_functions(tree)),
            "Classes": "; ".join(get_classes(tree)),
            "Imports": "; ".join(get_imports(tree)),
            "Has Main Guard": has_main_guard(tree),
            "Syntax": "PASS",
        })

    except Exception as error:
        rows.append({
            "Relative Path": str(path.relative_to(ROOT)),
            "File Name": path.name,
            "Size KB": round(path.stat().st_size / 1024, 2),
            "Lines": "",
            "Description": str(error),
            "Functions": "",
            "Classes": "",
            "Imports": "",
            "Has Main Guard": "",
            "Syntax": "ERROR",
        })


fields = [
    "Relative Path",
    "File Name",
    "Size KB",
    "Lines",
    "Description",
    "Functions",
    "Classes",
    "Imports",
    "Has Main Guard",
    "Syntax",
]

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


print("=" * 65)
print("DETAILED PYTHON SCRIPT INVENTORY")
print("=" * 65)
print("Project scripts inspected:", len(files))
print("Syntax errors:", sum(row["Syntax"] == "ERROR" for row in rows))
print(
    "Scripts with main guard:",
    sum(row["Has Main Guard"] is True for row in rows)
)
print(
    "Scripts with module descriptions:",
    sum(
        row["Description"] != "No module-level description"
        and row["Syntax"] == "PASS"
        for row in rows
    )
)
print("Detailed inventory:", OUTPUT)
print("\nNo project scripts were modified.")
