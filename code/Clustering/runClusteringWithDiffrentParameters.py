
import json

from pathlib import Path

from clusteringStart2Finish import clusteringStart2Finish

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def run_clustering_diffrent_t_parameter(name, prediction_file, cluster_gt_file):


    results = {}
    for t in range(0,100,10):
        name_run = name+"_t_"+str(t/100)
        result = clusteringStart2Finish(name_run,prediction_file,cluster_gt_file,t=t/100, create_report=True)
        print(t/100)
        results[t]=result

    #Gesamt-Report berechnen

    report = {
        key: value["Gesamt-Metriken"]
        for key, value in results.items()
        if "Gesamt-Metriken" in value
        }
    print(report)

    report_file = PROJECT_ROOT / "reports+configs" / "reports_clustering" / str(name + "_multiple_parameters_report.json")

    with open(report_file, "w") as file: #Speichern der Evaluation des Clusterings
        json.dump(report, file, indent=4)


if __name__ == "__main__":
    ground_truth_clusters_path = PROJECT_ROOT / "data" / "NewJSONFormatData" / "dblp_cluster_full_final.json"

    distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / "DBLP_NN_distMatrices.pkl"

    run_clustering_diffrent_t_parameter("DBLP_diffrent_t_Values_10", distMatrices_file, ground_truth_clusters_path)