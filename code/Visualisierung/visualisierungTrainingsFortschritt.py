from pathlib import Path
import json

import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
report_file = "config_3_26_07_26-22_25_report.json" # standard config_file wenn keine über die Console spezifiziert wurde
if len(sys.argv) > 1:
    config_file = sys.argv[1]



with open(PROJECT_ROOT /"reports+configs"/"reports" /report_file, "r") as file:
    config_data = json.load(file)