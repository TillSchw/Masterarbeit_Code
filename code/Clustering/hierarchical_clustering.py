
import pickle
import json
import pyandre

from collections import defaultdict

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import numpy as np
from pathlib import Path

from tqdm import tqdm




def createPaperToClusterDict(data_cluster_file,blockID):
    paper_dict = {}
    #print(data_json[blockID])
    for cluster in  data_cluster_file[blockID]["Clusters"]:
        for paper in cluster["authorship_Records"]:
            #paper_dict[paper["paper_id"]] = cluster_id #Alte Version mit nur Paper ID als Identfier=>Umstieg auf Authorship Records
            paper_dict[paper["paper_id"]+"#"+str(paper["position"])] = cluster["author_id"] #Verwendet die in der Clusterfile festgelegte Autor_ID #Haben alle Cluster eine??

    return paper_dict




def hierarchical_clustering_file(distMatrices_file,ground_truth_cluster_file ,outputfile, t=0.5):
    with open(distMatrices_file, "rb") as f:
        data_distMatrices = pickle.load(f)

    with open(ground_truth_cluster_file, "r") as f:
        data_gt_clusters = json.load(f)



    pred_clusters = {}
    for block in tqdm(data_distMatrices.keys(), desc="Hierarchical Clustering"):
        found_clusters = hierarchical_clustering_block(data_distMatrices,data_gt_clusters,block,t)
        pred_clusters[block] = found_clusters



    with open(outputfile, "w") as file: #Speichern der vorhergesagten Cluster/Profile
        json.dump(pred_clusters, file, indent=4)









def hierarchical_clustering_block(data_distMatrices, data_gt_clusters, block, t):
    papers = data_distMatrices[block]["records"]
    # Eine Liste mit Papers # Jetzt mit Authorship Records # Name der Variable bleibt aus Legacy Gründen bestehen
    distMatrix = np.array(data_distMatrices[block]["matrix"])
    condensed = squareform(distMatrix)

    Z = linkage(condensed, method="average")

    labels = fcluster(
        Z,
        t=t,
        criterion="distance"
    )

    # Ground Truth Cluster
    paper_dict = createPaperToClusterDict(data_gt_clusters, block)

    labels = labels.astype(int).tolist()


    pred_clusters = defaultdict(list)
    true_clusters = defaultdict(list)

    for paper, pred in zip(papers, labels):
        pred_clusters[pred].append(paper)

    for paper in papers:
        true_clusters[paper_dict[paper]].append(paper)


    return {"BlockID": block, "Predicted Clusters": pred_clusters, "True Clusters": true_clusters}












if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    distance_matrices_path = PROJECT_ROOT / "data" / "DistanzMatrizen" / "distance_matrices_3.pkl"

    ground_truth_clusters_path = PROJECT_ROOT / "data" / "NewJSONFormatData" / "kisti_Cluster_FULL.json"


