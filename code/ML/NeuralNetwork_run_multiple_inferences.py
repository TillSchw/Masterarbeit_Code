
from pathlib import Path

from NeuralNetwork_inference_2 import createPredictions_NN

import pandas as pd






def run_multiple_inferences(test_datasets, modelle,report_output_file):
    metrics_dict = {}
    for dataset in test_datasets:
        for model in modelle:
            basis_name=dataset + "_" + model
            print(basis_name)
            metrics = createPredictions_NN(test_datasets[dataset],modelle[model], basis_name)
            metrics_dict[basis_name] = {
                "Modell": model,
                "Testdatensatz": dataset,
                "Metriken": metrics }

    save_metrics_to_csv(metrics_dict,report_output_file)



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





    test_datasets = { "DBLP_test" :  PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TEST_SMALL_scaled_embeddings.csv",
                      "Arnetminer_test" : PROJECT_ROOT / "data" / "TrainingData" / "Arnetminer_TEST_scaled.csv",
                      "KISTI_test": PROJECT_ROOT / "data" / "TrainingData" / "KISTI_TEST_scaled.csv",
                    "PubMed_test": PROJECT_ROOT / "data" / "TrainingData" / "PubMed_TEST_scaled.csv",
                    "QIAN_test": PROJECT_ROOT / "data" / "TrainingData" / "QIAN_TEST_scaled.csv",
                    "zbMATH_test" : PROJECT_ROOT / "data" / "TrainingData" / "zbMATH_TEST_scaled.csv", }



    NN_modelle = {
        "DBLP_train": PROJECT_ROOT / "models" / "config_DBLP_s_mediumNN_23_11_26-01_23"/ "config_DBLP_s_mediumNN_final.pth",
        "Arnetminer_train": PROJECT_ROOT / "models" / "config_Arnetminer_mediumNN_23_11_26-03_04"/ "config_Arnetminer_mediumNN_final.pth",
        "KISTI_train":PROJECT_ROOT / "models" / "config_KISTI_mediumNN_22_11_26-23_27" / "config_KISTI_mediumNN_final.pth",
        "PubMed_train":PROJECT_ROOT / "models" /"config_PubMed_mediumNN_23_11_26-00_48"/"config_PubMed_mediumNN_final.pth",
        "QIAN_train": PROJECT_ROOT / "models" / "config_QIAN_mediumNN_23_11_26-03_27" / "config_QIAN_mediumNN_final.pth",
        "zbMATH_test": PROJECT_ROOT / "models" /"config_zbMATH_mediumNN_23_11_26-01_02"/"config_zbMATH_mediumNN_final.pth",}

    report_output_file =  PROJECT_ROOT / "results" / "ALL_DATASETS_NN.csv"

    run_multiple_inferences(test_datasets, NN_modelle, report_output_file)

















