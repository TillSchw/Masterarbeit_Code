from pathlib import Path

from conventional_ML_inference import conventional_ML_inference

import pandas as pd

from conventional_ML_training import trainModell,evaluateModell, saveReport
from pathlib import Path
from pprint import pprint
from code.Clustering.create_DistMatrix import createDistMatrix
from code.Hilfsprogramme.uniteCSV_Files import combine_csv_files

#Anmerkung zu Split:
#Den ganzen Testdatensatz des dhdd Datensatzes auf einmal einzulesen und für Vorhersagen zu verwenden hat nicht gut funktioniert
#=>Dieser wurde in eine Reihe kleinerer einzelner CSV-Dateien aufgespalten, die jeweils einzeln aufgerufen wurden

def run_multiple_inferences_RF(test_datasets, modelle,report_output_file, isNotSplit = True):
    metrics_dict = {}

    for model in modelle:

        pred_outputfile_list = []

        for dataset in test_datasets:

            basis_name=dataset + "_" + model
            print(basis_name)
            pred_outputfile   = PROJECT_ROOT / "data" / "PredictedSimilarities" /(basis_name + "_RF_pred.csv")
            pred_outputfile_list.append(pred_outputfile)
            metrics = conventional_ML_inference(modelle[model],test_datasets[dataset],  pred_outputfile, returnEvaluation=True)

            metrics_dict[basis_name] = {
                "Modell": model,
                "Testdatensatz": dataset,
                "Metriken": metrics }

            if isNotSplit:
                distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" /"RF_Matrizen" / str(basis_name + "_RF_distMatrices.pkl")
                createDistMatrix(pred_outputfile, distMatrices_file)

        if isNotSplit == False:  # Hier Logik für Split Files(Predfiles zusammenfügen, Alte Files Löschen, DistMatrizen erstellen,)
            name_dataset = "DBLP" # Einziges Dateset für das die Methode eingesetzt wird
            combinedCSV_file = PROJECT_ROOT / "data" / "PredictedSimilarities" /str(name_dataset+"_"+model+"_full_RF.csv")
            combine_csv_files(pred_outputfile_list, combinedCSV_file)
            delete_files(pred_outputfile_list)
            distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" /"RF_Matrizen" / str(name_dataset+"_"+model+"_full_RF_distMatrices.pkl")
            createDistMatrix(combinedCSV_file, distMatrices_file)


    save_metrics_to_csv(metrics_dict,report_output_file)


def delete_files(file_paths: list[str]) -> None:
    #Methode mit ChatGPT erzeugt
    for file_path in file_paths:
        path = Path(file_path)

        try:
            if path.is_file():
                path.unlink()
                print(f"Gelöscht: {path}")
            else:
                print(f"Nicht gefunden oder keine Datei: {path}")

        except OSError as e:
            print(f"Fehler beim Löschen von {path}: {e}")



def save_metrics_to_csv(metrics_dict, output_file="results.csv"):


    rows = []

    for basis_name, entry in metrics_dict.items():

        row = {
            "Basis": basis_name,
            "Modell": entry["Modell"],
            "Testdatensatz": entry["Testdatensatz"]
        }

        # Metriken übernehmen
        for metric_name, metric_value in entry["Metriken"].items():

            # Confusion Matrix separat auflösen
            if metric_name == "Confusion Matrix":
                for cm_name, cm_value in metric_value.items():
                    row[f"CM_{cm_name}"] = cm_value

            # Alle anderen Metriken direkt übernehmen
            else:
                row[metric_name] = metric_value

        rows.append(row)

    # DataFrame erstellen und CSV speichern
    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False, sep=";", encoding="utf-8-sig")

    return df



if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    """
    test_datasets = {
        f"DBLP_test_{x}": PROJECT_ROOT / "data" / "TrainingData" /
                         "DBLP_Test_Set" / f"fullDBLPData_TEST_embeddings_{x}.csv"

        for x in range(1, 207) #207
    }"""

     #"DBLP_test" :  PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TEST_SMALL_scaled_embeddings.csv"
    test_datasets = {
                      "Arnetminer_test" : PROJECT_ROOT / "data" / "TrainingData" / "Arnetminer_TEST.csv",
                      "KISTI_test": PROJECT_ROOT / "data" / "TrainingData" / "KISTI_TEST.csv",
                    "PubMed_test": PROJECT_ROOT / "data" / "TrainingData" / "PubMed_TEST.csv",
                    "QIAN_test": PROJECT_ROOT / "data" / "TrainingData" / "QIAN_TEST.csv",
                    "zbMATH_test" : PROJECT_ROOT / "data" / "TrainingData" / "zbMATH_TEST.csv", }

     #= {"DBLP_train": PROJECT_ROOT / "models" / "RF_Modells" / "config_DBLP_s_mediumNN_final.pth"}
    RF_modelle = {"DBLP_train": PROJECT_ROOT / "models" / "RF_Modells"/ "RF_DBLP.pkl",
        "Arnetminer_train": PROJECT_ROOT / "models" / "RF_Modells"/ "RF_Arnetminer.pkl",
         "KISTI_train":PROJECT_ROOT / "models" / "RF_Modells" / "RF_KISTI.pkl",
         "PubMed_train":PROJECT_ROOT / "models" /"RF_Modells"/"RF_PubMed.pkl",
         "QIAN_train": PROJECT_ROOT / "models" / "RF_Modells" / "RF_QIAN.pkl",
        "zbMATH_train": PROJECT_ROOT / "models" /"RF_Modells"/"RF_zbMATH.pkl",}

    report_output_file =  PROJECT_ROOT / "results" / "RF_DBLP_TEST_NEU.csv"

    run_multiple_inferences_RF(test_datasets, RF_modelle, report_output_file,isNotSplit=True)