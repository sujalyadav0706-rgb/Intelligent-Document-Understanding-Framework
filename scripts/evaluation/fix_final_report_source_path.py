
from pathlib import Path

base_dir = Path.cwd()

report_path = (
    base_dir
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "Final_Consolidated_Evaluation"
    / "final_consolidated_evaluation_report.txt"
)

source_path = (
    base_dir
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "Company_Address_Error_Source_Analysis"
    / "company_address_error_source_report.txt"
)

print("=" * 70)
print("FINAL REPORT SOURCE PATH CORRECTION")
print("=" * 70)

if not report_path.exists():
    raise FileNotFoundError(f"Report not found: {report_path}")

if not source_path.exists():
    raise FileNotFoundError(f"Diagnostic source report not found: {source_path}")

content = report_path.read_text(encoding="utf-8")

old_entry = (
    "NOT FOUND: Output\\NLP_Entity_Extraction\\"
    "Company_Address_Error_Source_Analysis\\"
    "company_address_error_source_report.txt"
)

new_entry = (
    "FOUND: Output\\NLP_Entity_Extraction\\"
    "V8_1_Test_Evaluation\\Company_Address_Error_Source_Analysis\\"
    "company_address_error_source_report.txt"
)

if old_entry not in content:
    print("The incorrect entry was not found.")
    print("Please inspect the existing report.")
else:
    content = content.replace(old_entry, new_entry)
    report_path.write_text(content, encoding="utf-8")
    print("Source path corrected successfully.")

print()
print("Verified source:", source_path.exists())
print("Updated report:", report_path.exists())
print("=" * 70)
