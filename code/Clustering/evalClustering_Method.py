#Datei enthält eine Methode, die 2 Dictionaries übergeben bekommt
#Die Dictionaries enthalten als Values die Auflistung von Records in einem gefundenen Cluster
#Das erste Dictionary steht für die tatsächlichen Cluster
#Das zweite Dictionarie für die gefundenen Cluster
#Zurückgegeben wird ein Dictionary, dass als Keys verschiedene Metriken enthält,

#Die Variablen Namen sprechen von "Papers" es handelt sich aber eher um Records also PaperID#Position
#Die Funktionsweise unterscheidet sich nicht, im vorherigen Clustering Schritt werden nur andere Stringnamen verwendet


import json
from pathlib import Path
import pyandre



def evalClusters(true_clusters, pred_clusters):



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

    # -----------------------------------------------------
    # Prüfen, ob die Paper-Mengen übereinstimmen
    # -----------------------------------------------------

    missing_in_prediction = true_papers - pred_papers
    additional_in_prediction = pred_papers - true_papers

    if missing_in_prediction or additional_in_prediction:


        if missing_in_prediction:
            print(
                "  Paper in True Clusters, aber nicht in "
                f"Predicted Clusters: {len(missing_in_prediction)}"
            )

        if additional_in_prediction:
            print(
                "  Paper in Predicted Clusters, aber nicht in "
                f"True Clusters: {len(additional_in_prediction)}"
            )

    # -----------------------------------------------------
    # Nur gemeinsame Papers für Pyandre verwenden
    # -----------------------------------------------------

    papers = pred_papers & true_papers

    if not papers:
        print("Keine gemeinsamen Paper.")
        return {"ERROR":"Keine gemeinsamen Paper"}

    # -----------------------------------------------------
    # Dict PaperID -> ARID
    # -----------------------------------------------------

    arid_dict = {}

    for paper in papers:
        arid_dict[paper] = pyandre.Arid(paper)

    # -----------------------------------------------------
    # Theoretische Cluster = True Clusters
    # -----------------------------------------------------

    t_clusters = []

    for true_cluster_id, true_cluster in true_clusters.items():

        # Nur Papers berücksichtigen, die auch vorhergesagt wurden
        new_cluster = [
            arid_dict[paper]
            for paper in true_cluster
            if paper in arid_dict
        ]

        # Leere Cluster nicht an Pyandre übergeben
        if new_cluster:
            t_clusters.append(
                pyandre.Cluster(new_cluster)
            )

    # -----------------------------------------------------
    # Empirische Cluster = Predicted Clusters
    # -----------------------------------------------------

    p_clusters = []

    for pred_cluster_id, pred_cluster in pred_clusters.items():

        # Nur Papers berücksichtigen, die auch im True Set sind
        new_cluster = [
            arid_dict[paper]
            for paper in pred_cluster
            if paper in arid_dict
        ]

        # Leere Cluster nicht an Pyandre übergeben
        if new_cluster:
            p_clusters.append(
                pyandre.Cluster(new_cluster)
            )

    # -----------------------------------------------------
    # Pyandre Result
    # -----------------------------------------------------

    if not t_clusters or not p_clusters:
        print( "Keine gültigen Cluster für Pyandre." )
        return {"ERROR":"Keine gültigen Cluster für Pyandre"}

    result = pyandre.Result(
        t_clusters,
        p_clusters
    )

    # -----------------------------------------------------
    # Metriken berechnen
    # -----------------------------------------------------

    acp = result.compute_average_cluster_purity()
    aap = result.compute_average_author_purity()

    # -----------------------------------------------------
    # Ergebnisse speichern
    # -----------------------------------------------------

    #acp_list.append(acp)
    #aap_list.append(aap)

    results = {
        "ACP": acp,
        "AAP": aap,
        "Number of Papers": len(papers),
        "Number of True Clusters": len(t_clusters),
        "Number of Predicted Clusters": len(p_clusters),
        "Missing Papers": len(missing_in_prediction),
        "Additional Papers": len(additional_in_prediction)
    }



    return results


if __name__ == "__main__":

    jsonfile = "predCluster_2607_1.json"

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    data_path = PROJECT_ROOT / "data" / "PredictedClusters"

    jsonfile = data_path / "predCluster_2607_1.json"


    with open(jsonfile, "r", encoding="utf-8") as f:
        data = json.load(f)

    #print()
    block1 = data["a kumar"]
    print(evalClusters(block1["True Clusters"], block1["Predicted Clusters"]))

