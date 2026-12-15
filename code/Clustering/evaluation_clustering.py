
from pathlib import Path
from enum import Enum, auto
import json
import pyandre

import math

class Metric(Enum):
    ACP = "ACP"
    AAP = "AAP"
    K = "K"
    bFa = "bFa"



 


def evaluate_Clustering_file(cluster_file, output_file, single = True, pool = False,
                             metriken = {Metric.ACP, Metric.AAP, Metric.K, Metric.bFa} , create_report = False ):

    #Single = Einzelne Blöcke
    #Weighted: Metriken der  Blöcke werden nach Anzahl der Records gewichtet (Ergebniss sollte identisch zu pool sein, aber weniger Rechenaufwand)







    with open(cluster_file, "r", encoding="utf-8") as f:
        cluster_data = json.load(f)

    results = {
        "Gesamt-Metriken": {"Anzahl Blöcke":len(cluster_data.keys())},
    }


    if single:
        average_acp = 0
        weighted_acp = 0

        weighted_aap = 0
        average_aap = 0

        weighted_k = 0
        average_k = 0

        weighted_bFa = 0
        average_bFa = 0

        confusionMatrix = {"TP":0,"FP":0,"TN":0,"FN":0}


        count_records = 0
        results["Block-Level Metriken"] = {}

        for block in cluster_data.keys():
            block_metrics = evaluateClustering_block(cluster_data[block]["True Clusters"], cluster_data[block]["Predicted Clusters"],metriken)
            results["Block-Level Metriken"][block] = block_metrics
            count_records+= block_metrics["Number of Records"]




            #Zur Erkennung unreiner Profile
            if block_metrics["Number of True Clusters"]>=2:
                #Positives Beispiel (Positiv = unneines Cluster)
                if block_metrics["Number of Predicted Clusters"]>=2:
                    confusionMatrix["TP"]+=1
                else:
                    confusionMatrix["FN"]+=1

            elif block_metrics["Number of True Clusters"] == 1:
                if block_metrics["Number of Predicted Clusters"]==1:
                    confusionMatrix["TN"]+=1
                elif block_metrics["Number of Predicted Clusters"]>=2:
                    confusionMatrix["FP"]+=1




            if Metric.ACP in metriken:
                average_acp+= block_metrics["ACP"]
                weighted_acp += block_metrics["Number of Records"] * block_metrics["ACP"]


            if Metric.AAP in metriken:
                average_aap+= block_metrics["AAP"]
                weighted_aap += block_metrics["Number of Records"] * block_metrics["AAP"]

            if Metric.K in metriken:
                average_k+= block_metrics["K"]
                weighted_k += block_metrics["Number of Records"] * block_metrics["K"]

            if Metric.bFa in metriken:
                average_bFa+= block_metrics["bFa"]
                weighted_bFa += block_metrics["Number of Records"] * block_metrics["bFa"]


        if Metric.ACP in metriken:
            results["Gesamt-Metriken"]["Average_ACP"] = average_acp/ len(cluster_data.keys())
            results["Gesamt-Metriken"]["Weighted_ACP"] = weighted_acp/ count_records

        if Metric.AAP in metriken:
            results["Gesamt-Metriken"]["Average_AAP"] = average_aap / len(cluster_data.keys())
            results["Gesamt-Metriken"]["Weighted_AAP"] = weighted_aap/ count_records

        if Metric.K in metriken:
            results["Gesamt-Metriken"]["Average_K"] = average_k / len(cluster_data.keys())
            results["Gesamt-Metriken"]["Weighted_K"] = weighted_k / count_records

        if Metric.bFa in metriken:
            results["Gesamt-Metriken"]["Average_bFa"] = average_bFa / len(cluster_data.keys())
            results["Gesamt-Metriken"]["Weighted_bFa"] = weighted_bFa / count_records

        results["Gesamt-Metriken"]["Konfusions-Matrix-unreine-Profil-Erkennung"] = confusionMatrix





    if pool:
        pool_true_clusters = {}
        pool_pred_clusters = {}


        for block in cluster_data.keys():

            for cluster_id in cluster_data[block]["True Clusters"].keys():
                pool_true_clusters[block+"#"+cluster_id] = cluster_data[block]["True Clusters"][cluster_id]

            for cluster_id in cluster_data[block]["Predicted Clusters"].keys():
                pool_pred_clusters[block+"#"+cluster_id] = cluster_data[block]["Predicted Clusters"][cluster_id]
                #block+"#"+cluster_id da die Vorhergesagten Cluster die gleichen Namen haben




        results["Gesamt-Metriken"]["Pool"]=evaluateClustering_block(pool_true_clusters, pool_pred_clusters, metriken)

    #print(results)
    if create_report:
        print("Create Report and save it in: ", output_file)

        with open(output_file, "w") as file: #Speichern der Evaluation des Clusterings
            json.dump(results, file, indent=4)

    return results





def evaluateClustering_block(true_clusters, pred_clusters,metriken = {Metric.ACP, Metric.AAP, Metric.K, Metric.bFa}):

    #Variablen Namen sprechen aus Legacy Gründen von Papers, obwohl eigentlich Records gemeint sind
    pred_papers = {
        paper
        for cluster in pred_clusters.values()
        for paper in cluster
    }

    true_papers = {
        paper
        for cluster in true_clusters.values()
        for paper in cluster
    }

    papers = pred_papers & true_papers

    if not papers:
        print("Keine gemeinsamen Paper.")
        return {"ERROR":"Keine gemeinsamen Paper"}





    arid_dict = {}

    for paper in papers:
        arid_dict[paper] = pyandre.Arid(paper)

    true_clusters_pyandre = []
    for true_cluster_id, true_cluster in true_clusters.items():


        new_cluster = [
            arid_dict[paper]
            for paper in true_cluster
            if paper in arid_dict
        ]

        # Leere Cluster nicht an Pyandre übergeben
        if new_cluster:
            true_clusters_pyandre.append(
                pyandre.Cluster(new_cluster)
            )

    pred_clusters_pyandre = []

    for pred_cluster_id, pred_cluster in pred_clusters.items():


        new_cluster = [
            arid_dict[paper]
            for paper in pred_cluster
            if paper in arid_dict
        ]

        # Leere Cluster nicht an Pyandre übergeben
        if new_cluster:
            pred_clusters_pyandre.append(
                pyandre.Cluster(new_cluster)
            )

    if not true_clusters_pyandre or not pred_clusters_pyandre:
        print( "Keine gültigen Cluster für Pyandre." )
        return {"ERROR":"Keine gültigen Cluster für Pyandre"}

    result = pyandre.Result(
        true_clusters_pyandre,
        pred_clusters_pyandre
    )


    results = {
        "Number of Records": len(papers),
        "Number of True Clusters": len(true_clusters_pyandre),
        "Number of Predicted Clusters": len(pred_clusters_pyandre)}

    if Metric.ACP in metriken:
        results["ACP"]= result.compute_average_cluster_purity()

    if Metric.AAP in metriken:
        results["AAP"]= result.compute_average_author_purity()

    if Metric.K in metriken:
        results["K"]=  result.compute_k()

        #print("K-Pyandre:", result.compute_k() )
        #print("K-berechnet:",math.sqrt(results["ACP"]*results["AAP"]) )

    if Metric.AAP in metriken:
        results["bFa"]= result.compute_bfa()





    return results







if __name__ == "__main__":

    pred_name = "test1911_clusters.json"

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    cluster_file = PROJECT_ROOT / "data" / "PredictedClusters" / pred_name


    output_file = PROJECT_ROOT / "reports+configs" / "reports_clustering" / "testClusteringEval_4.json"
    evaluate_Clustering_file(cluster_file,output_file, pool=True)



