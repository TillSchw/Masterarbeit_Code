import pickle
import json
import pyandre
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


from collections import defaultdict
from collections import Counter
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import numpy as np
from pathlib import Path



PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


distance_matrices_path = PROJECT_ROOT /"data"/"DistanzMatrizen"/"distance_matrices_3.pkl"

#"data/DistanzMatrizen/distance_matrices.pkl"
with open(distance_matrices_path, "rb") as f:
    data = pickle.load(f)



ground_truth_clusters_path = PROJECT_ROOT / "data" /"NewJSONFormatData"/"kisti_Cluster_FULL.json"

#"data/NewJSONFormatData/kisti_Cluster_FULL.json"

with open(ground_truth_clusters_path, "r") as f:
    data_json = json.load(f)


def createPaperToClusterDict(data_json,blockID):
    paper_dict = {}
    #print(data_json[blockID])
    for cluster_id, cluster in enumerate(data_json[blockID]["Clusters"]):
        for paper in cluster["authorship_Records"]:
            #paper_dict[paper["paper_id"]] = cluster_id #Alte Version mit nur Paper ID als Identfier=>Umstieg auf Authorship Records
            paper_dict[paper["paper_id"]+"#"+str(paper["position"])] = cluster_id


    return paper_dict


acp_list = []
aap_list = []

acp_list_pyandre = []
aap_list_pyandre = []


json_data = {}

for block in data.keys():

    papers =data[block]["papers"] # Eine Liste mit Papers # Jetzt mit Authorship Records # Name der Variable bleibt aus Legacy Gründen bestehen
    distMatrix = np.array(data[block]["matrix"])
    condensed = squareform(distMatrix)

    Z = linkage(condensed, method="average")


    labels = fcluster(
        Z,
        t=0.5,
        criterion="distance"
    )

    #Ground Truth Cluster
    paper_dict = createPaperToClusterDict(data_json, block)

    labels = labels.astype(int).tolist()



    #cacluclate average cluster purity (ACP) and the average author purity (AAP)

    # map paper -> predicted cluster
    pred_clusters = defaultdict(list)
    true_clusters = defaultdict(list)

    for paper, pred in zip(papers, labels):
        pred_clusters[pred].append(paper)

    for paper in papers:
        true_clusters[paper_dict[paper]].append(paper)


    #Erzeugen experimentell die gleichen Werte
    """
    #ACP Metrik 

    summe_acp = 0

    for pred_cluster in pred_clusters:

        for true_cluster in true_clusters:


            summe_acp+= (len(set(true_clusters[true_cluster]).intersection(pred_clusters[pred_cluster])))**2/len(pred_clusters[pred_cluster])






    acp = summe_acp / len(papers)
    # print("OWN ACP VALUE: ", acp  )

    acp_list.append(acp)



    #AAP Metrik
    summe_aap = 0

    for true_cluster in true_clusters:

        for pred_cluster in pred_clusters:
            summe_aap += (len(set(pred_clusters[pred_cluster]).intersection(true_clusters[true_cluster]))) ** 2 / len(
                true_clusters[true_cluster])

    aap = summe_aap / len(papers)
    #print(aap)
    aap_list.append(aap) """



    #Pyandre Metriken

    #Dict PaperID zu arid
    arid_dict = {}
    for paper in papers:
        arid_dict[paper] = pyandre.Arid(paper)


    #Theoretische Cluster #Tatsächliche Cluster
    t_Clusters = []
    for true_cluster in true_clusters:
        new_cluster = []
        for paper in true_clusters[true_cluster]:
            new_cluster.append(arid_dict[paper])
        t_Clusters.append(
            pyandre.Cluster(new_cluster)
        )

    #Empirische Cluster #Vorhergesagte Cluster
    e_Clusters = []
    for pred_cluster in pred_clusters:
        new_cluster = []
        for paper in pred_clusters[pred_cluster]:
            new_cluster.append(arid_dict[paper])
        e_Clusters.append(
            pyandre.Cluster(new_cluster)
        )

    result = pyandre.Result(t_Clusters, e_Clusters)

    acp = result.compute_average_cluster_purity()
    acp_list_pyandre.append(acp)

    aap = result.compute_average_author_purity()
    aap_list_pyandre.append(aap)




    json_data[block] = {
        "Predicted Clusters": pred_clusters,
        "True Clusters": true_clusters,
        "Metriken": {
            "ACP":acp,
            "AAP":aap,

        }

    }




#print("Mean ACP:", np.mean(acp_list))
print("Mean ACP:", np.mean(acp_list_pyandre))

#print("Mean AAP:", np.mean(aap_list))
print("Mean AAP:", np.mean(aap_list_pyandre))



json_data["Gesamt-Metriken"] = {
                                "Mean-ACP": np.mean(acp_list_pyandre),
                                "Mean-AAP": np.mean(aap_list_pyandre)
                                }



outputFileName = "predCluster_2607_1.json"
predicted_clusters_path = PROJECT_ROOT /"data"/"PredictedClusters"/outputFileName
#data/PredictedClusters/predCluster_1
with open( predicted_clusters_path, "w") as file:
    json.dump(json_data, file, indent=4)