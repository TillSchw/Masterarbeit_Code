
import json

from pathlib import Path

from pyparsing import results

from clusteringStart2Finish import clusteringStart2Finish

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
import pandas as pd
from tqdm import tqdm

def run_clustering_diffrent_t_parameter(name, prediction_file, cluster_gt_file, create_json_report=True):


    results = {}
    for t in range(0,100+1,10):
        name_run = name+"_t_"+str(t/100)
        result = clusteringStart2Finish(name_run,prediction_file,cluster_gt_file,t=t/100, create_report=False)
        print(t/100)
        results[t]=result

    #Gesamt-Report berechnen

    report = {
        key: value["Gesamt-Metriken"]
        for key, value in results.items()
        if "Gesamt-Metriken" in value
        }
    #print(report)

    report_file = PROJECT_ROOT / "reports+configs" / "reports_clustering" / str(name + "_multiple_parameters_report.json")
    if create_json_report:
        with open(report_file, "w") as file: #Speichern der Evaluation des Clusterings
            json.dump(report, file, indent=4)

    return report


def runMultipleFilesMultipleParameters():
    name_reportfile = PROJECT_ROOT / "results" / "Arnetminer_multiple_runs.csv"
    cluster_gt_file = PROJECT_ROOT / "data" / "NewJSONFormatData" / "Arnetminer_Clusters.json"
    file_list= [
        {"name": "Arnetminer_NN", "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "NN_Matrizen" /"Arnetminer_test_Arnetminer_train_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "Arnetminer_Clusters.json"},
        {"name": "DBLP_NN","dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" /"NN_Matrizen" /"Arnetminer_test_DBLP_train_distMatrices.pkl",
            "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "dblp_cluster_full_final.json"},
        {"name": "KISTI_NN",
         "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "NN_Matrizen" / "Arnetminer_test_KISTI_train_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "kisti_Cluster.json"},
        {"name": "PubMed_NN",
         "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "NN_Matrizen" / "Arnetminer_test_PubMed_train_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "PubMed_Clusters.json"},
        {"name": "QIAN_NN",
         "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "NN_Matrizen" / "Arnetminer_test_QIAN_train_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "QIAN_Clusters.json"},
        {"name": "zbMATH_NN",
         "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "NN_Matrizen" / "Arnetminer_test_zbMATH_train_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "zbMATH_Clusters.json"},

        {"name": "Arnetminer_RF",
         "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "RF_Matrizen" / "Arnetminer_test_Arnetminer_train_RF_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "Arnetminer_Clusters.json"},
        {"name": "DBLP_RF",
         "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "RF_Matrizen" / "Arnetminer_test_DBLP_train_RF_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "dblp_cluster_full_final.json"},
        {"name": "KISTI_RF",
         "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "RF_Matrizen" / "Arnetminer_test_KISTI_train_RF_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "kisti_Cluster.json"},
        {"name": "PubMed_RF",
         "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "RF_Matrizen" / "Arnetminer_test_PubMed_train_RF_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "PubMed_Clusters.json"},
        {"name": "QIAN_RF",
         "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "RF_Matrizen" / "Arnetminer_test_QIAN_train_RF_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "QIAN_Clusters.json"},
        {"name": "zbMATH_RF",
         "dist_matr": PROJECT_ROOT / "data" / "DistanzMatrizen" / "RF_Matrizen" / "Arnetminer_test_zbMATH_train_RF_distMatrices.pkl",
         "cluster_gt_file": PROJECT_ROOT / "data" / "NewJSONFormatData" / "zbMATH_Clusters.json"},]


    results = {}
    for element in tqdm(file_list, desc="Führe Clusterings durch"):

        results[element["name"]] = run_clustering_diffrent_t_parameter(element["name"],
                                        element["dist_matr"],cluster_gt_file , create_json_report=False)
        #element["cluster_gt_file"]


    resultsToCSV(results, name_reportfile)





def resultsToCSV(results, name_reportfile):
    rows = []

    for train, t_values in results.items():
        for t_wert, metrics in t_values.items():
            row = {
                "Train": train,
                "t-Wert": t_wert
            }
            row.update(metrics)
            rows.append(row)

    # DataFrame erstellen
    df = pd.DataFrame(rows)

    # Als CSV speichern
    df.to_csv(name_reportfile, index=False, sep=";", encoding="utf-8-sig")










    #Save to CSV





if __name__ == "__main__":
    #ground_truth_clusters_path = PROJECT_ROOT / "data" / "NewJSONFormatData" / "dblp_cluster_full_final.json"

    #distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / "DBLP_NN_distMatrices.pkl"
    gtfile = ["kisti_Cluster_FULL.json", "kisti_Cluster.json", "PubMed_Clusters.json", "QIAN_Clusters.json",
              "zbMATH_Clusters.json"]
    #run_clustering_diffrent_t_parameter("DBLP_diffrent_t_Values_10", distMatrices_file, ground_truth_clusters_path)

    runMultipleFilesMultipleParameters()