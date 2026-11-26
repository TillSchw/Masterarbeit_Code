
from pathlib import Path

import json
import csv





def getKonfusionMatrixFromReportToCSV(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as file:
        data = json.load(file)
    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter=",")

        # CSV-Header
        writer.writerow(["t", "TN", "FN", "TP", "FP"])

        # Alle oberen Keys der JSON-Datei durchlaufen
        for t, values in data.items():
            # Konfusionsmatrix auslesen
            confusion_matrix = values.get(
                "Konfusions-Matrix-unreine-Profil-Erkennung", {}
            )

            # Werte in CSV schreiben
            writer.writerow([
                t,
                confusion_matrix.get("TN", 0),
                confusion_matrix.get("FN", 0),
                confusion_matrix.get("TP", 0),
                confusion_matrix.get("FP", 0)
            ])






if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    input_file = PROJECT_ROOT  / "reports+configs" / "reports_clustering"/ "DBLP_diffrent_t_Values_multiple_parameters_report.json"

    output_file = PROJECT_ROOT/ "results" / "confusionMatrixclustering.csv"
    getKonfusionMatrixFromReportToCSV(input_file, output_file)