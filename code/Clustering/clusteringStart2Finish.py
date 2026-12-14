

from pathlib import Path
from create_DistMatrix import createDistMatrix
from hierarchical_clustering import hierarchical_clustering_file
from evaluation_clustering import evaluate_Clustering_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def clusteringStart2Finish(name, distMatrices_file, cluster_gt_file, t=0.5, create_report = True, pool = False):




    #Die Distanzmatrizen werden jetzt am Ende der Inferenz erstellt
    """#1. Distanz Matrix erstellen

    print("Erstelle Distanz Matrizen...")
    distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / str(name + "_distMatrices.pkl")
    createDistMatrix(prediction_file, distMatrices_file)"""

    #Clustering durchführen
    print("Führe hieraschiches Clustering durch")
    cluster_file = PROJECT_ROOT / "data" / "PredictedClusters" / str(name+"_clusters.json")

    hierarchical_clustering_file(distMatrices_file, cluster_gt_file,cluster_file, t=t)

    # Clustering evaluieren
    print("Evaluiere Clustering...")
    report_file = PROJECT_ROOT / "reports+configs" / "reports_clustering" / str(name+"_report.json")
    return evaluate_Clustering_file(cluster_file, report_file, single=True, pool=pool,create_report=create_report)

if __name__ == "__main__":

    #distance_matrices_path = PROJECT_ROOT / "data" / "DistanzMatrizen" / "distance_matrices_3.pkl"

    #ground_truth_clusters_path = PROJECT_ROOT / "data" / "NewJSONFormatData" / "dblp_cluster_full_final.json"
    ground_truth_clusters_path =  PROJECT_ROOT / "data" / "NewJSONFormatData" / "Arnetminer_Clusters.json"
    """prediction_file_name = "pred6_2007.csv"
    pred_file = PROJECT_ROOT / "data" / "PredictedSimilarities" / prediction_file_name"""

    distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / "RF_Matrizen" / "Arnetminer_test_DBLP_train_RF_distMatrices.pkl" #PROJECT_ROOT / "data" / "DistanzMatrizen" / "dblp_test_full_dblp_train.pkl"

    name = "DBLP_FULL_Test_DBLP_train"


    clusteringStart2Finish(name,distMatrices_file,ground_truth_clusters_path, t=1  )
