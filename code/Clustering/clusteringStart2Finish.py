

from pathlib import Path
from create_DistMatrix import createDistMatrix
from hierarchical_clustering import hierarchical_clustering_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def clusteringStart2Finish(name, prediction_file, cluster_gt_file, t=0.5):





    #1. Distanz Matrix erstellen

    print("Erstelle Distanz Matrizen...")
    distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / str(name + "_distMatrices.pkl")
    createDistMatrix(prediction_file, distMatrices_file)

    #Clustering durchführen
    print("Führe hieraschiches Clustering durch")
    cluster_file = PROJECT_ROOT / "data" / "PredictedClusters" / str(name+"_clusters.json")

    hierarchical_clustering_file(distMatrices_file, cluster_gt_file,cluster_file, t=t )

    #Clustering evaluieren


if __name__ == "__main__":

    distance_matrices_path = PROJECT_ROOT / "data" / "DistanzMatrizen" / "distance_matrices_3.pkl"

    ground_truth_clusters_path = PROJECT_ROOT / "data" / "NewJSONFormatData" / "kisti_Cluster_FULL.json"

    prediction_file_name = "pred6_2007.csv"
    pred_file = PROJECT_ROOT / "data" / "PredictedSimilarities" / prediction_file_name


    clusteringStart2Finish("test1911",pred_file,ground_truth_clusters_path  )
