from pathlib import Path

from clusteringStart2Finish import clusteringStart2Finish
from code.JSON_Code import Metriken
import os
import csv
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

ground_truth_dict={"DBLP": PROJECT_ROOT / "data" / "NewJSONFormatData" / "dblp_cluster_full_final.json",
"Arnetminer": PROJECT_ROOT / "data" / "NewJSONFormatData" / "Arnetminer_Clusters.json",
"KISTI": PROJECT_ROOT / "data" / "NewJSONFormatData" / "kisti_Cluster.json",
"PubMed": PROJECT_ROOT / "data" / "NewJSONFormatData" / "PubMed_Clusters.json",
"QIAN": PROJECT_ROOT / "data" / "NewJSONFormatData" / "QIAN_Clusters.json",
"zbMATH": PROJECT_ROOT / "data" / "NewJSONFormatData" / "zbMATH_Clusters.json"}




a = ["Arnetminer","KISTI", "PubMed", "QIAN" , "zbMATH" ]


"""
def clusteringResultsToCSV(results, outputfile):

    # Metriken aus dem ersten Ergebnis ermitteln
    first_filename = next(iter(results))
    metriken = results[first_filename]["Metriken"]["Gesamt-Metriken"]

    # CSV-Spalten definieren
    fieldnames = [
        "Testdatensatz",
        "Modell_Trainingsatz"
    ] + list(metriken.keys())

    # CSV-Datei erstellen und beschreiben
    with open(outputfile, mode="w", newline="", encoding="utf-8") as csvfile:

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, delimiter=";")

        # Spaltenüberschriften schreiben
        writer.writeheader()

        # Für jede Datei eine Zeile erzeugen
        for filename, daten in results.items():

            row = {
                "Testdatensatz": daten["Testdatensatz"],
                "Modell_Trainingsatz": daten["Modell_Trainingsatz"]
            }

            # Metriken hinzufügen
            row.update(daten["Metriken"]["Gesamt-Metriken"])

            writer.writerow(row) """

def clusteringResultsToCSV(results, outputfile):
    #CSV Code ist ChatGPT generiert
    if not results:
        print("Keine Clustering-Ergebnisse vorhanden.")
        return

    # Metriken aus dem ersten Ergebnis ermitteln
    first_filename = next(iter(results))
    metriken = results[first_filename]["Metriken"]["Gesamt-Metriken"]

    # Pool-Dictionary separat behandeln
    pool_metriken = metriken.get("Pool", {})

    # Spalten definieren
    fieldnames = [
        "Testdatensatz",
        "Modell_Trainingsatz"
    ]

    # Alle normalen Metriken hinzufügen (außer Pool)
    fieldnames += [key for key in metriken.keys() if key != "Pool"]

    # Elemente aus Pool als eigene Spalten hinzufügen
    fieldnames += list(pool_metriken.keys())

    # CSV erstellen
    with open(outputfile, mode="w", newline="", encoding="utf-8") as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames,
            delimiter=";"
        )

        writer.writeheader()

        for filename, daten in results.items():

            gesamt_metriken = daten["Metriken"]["Gesamt-Metriken"]

            row = {
                "Testdatensatz": daten["Testdatensatz"],
                "Modell_Trainingsatz": daten["Modell_Trainingsatz"]
            }

            # Normale Metriken übernehmen
            row.update({
                key: value
                for key, value in gesamt_metriken.items()
                if key != "Pool"
            })

            # Pool-Metriken auflösen
            row.update(gesamt_metriken.get("Pool", {}))

            writer.writerow(row)
def runMultipleClustering(directory, outputfile, typeModell):
    #Code ist etwas idiosynkratisch aufgebaut

    results = {}

    files = os.listdir(directory)
    for filename in tqdm(files, desc="Bearbeite Dateien", unit="Datei"):
        file = os.path.join(directory, filename)


        split_filename = filename.split("_")# Baut auf der von mir verwendeten Namensgebung der Dateien auf


        results[filename] = {}
        results[filename]["Modell_Trainingsatz"] = split_filename[2]
        results[filename]["Testdatensatz"] = split_filename[0]

        gt_file = ground_truth_dict[split_filename[0]] #Weiter oben in der Datei festgelegt
        name = typeModell+"_Train_"+split_filename[2] +"_Test_" +split_filename[0]
        results[filename]["Metriken"] = clusteringStart2Finish(name, file,gt_file,create_report=False,pool=False)


    clusteringResultsToCSV(results,outputfile)





if __name__ == "__main__":

    data_path = PROJECT_ROOT / "data" / "DistanzMatrizen" /  "NN_Matrizen"

    outputfile = PROJECT_ROOT/"results"/ "clustering_NN_Results.csv"

    runMultipleClustering(data_path, outputfile ,"NN")

    pass