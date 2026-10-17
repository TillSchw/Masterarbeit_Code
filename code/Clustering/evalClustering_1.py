import json
from pathlib import Path
import pyandre


def evaluate_clusters(data_path):
    """
    Bewertet vorhergesagte Cluster gegenüber den tatsächlichen Clustern
    mit Pyandre.

    Die JSON-Datei muss folgende Struktur besitzen:

    {
        "blockID1": {
            "Predicted Clusters": {
                "5": ["7207895#0", "7308298#1"],
                "16": ["10306627#0"]
            },
            "True Clusters": {
                "15": ["10184291#0", "1151748#1"]
            }
        },
        "blockID2": {
            ...
        }
    }

    Parameters
    ----------
    jsonfile : str
        Name der JSON-Datei im data/PredictedClusters-Verzeichnis.

    Returns
    -------
    dict
        Ergebnisse pro Block sowie aggregierte Ergebnisse.
    """

    # ---------------------------------------------------------
    # 1. Pfad zur JSON-Datei
    # ---------------------------------------------------------



    # JSON laden
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # ---------------------------------------------------------
    # 2. Ergebnislisten
    # ---------------------------------------------------------

    acp_list = []
    aap_list = []

    # Ergebnisse pro Block
    block_results = {}

    # ---------------------------------------------------------
    # 3. Jeden Block einzeln auswerten
    # ---------------------------------------------------------

    for block_id, block_data in data.items():

        pred_clusters = block_data.get("Predicted Clusters", {})
        true_clusters = block_data.get("True Clusters", {})

        # -----------------------------------------------------
        # Alle Paper des Blocks sammeln
        # -----------------------------------------------------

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
            print(f"\nWarnung in Block {block_id}:")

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
            print(f"Block {block_id}: Keine gemeinsamen Papers.")
            continue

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

        e_clusters = []

        for pred_cluster_id, pred_cluster in pred_clusters.items():

            # Nur Papers berücksichtigen, die auch im True Set sind
            new_cluster = [
                arid_dict[paper]
                for paper in pred_cluster
                if paper in arid_dict
            ]

            # Leere Cluster nicht an Pyandre übergeben
            if new_cluster:
                e_clusters.append(
                    pyandre.Cluster(new_cluster)
                )

        # -----------------------------------------------------
        # Pyandre Result
        # -----------------------------------------------------

        if not t_clusters or not e_clusters:
            print(
                f"Block {block_id}: Keine gültigen Cluster "
                "für Pyandre."
            )
            continue

        result = pyandre.Result(
            t_clusters,
            e_clusters
        )

        # -----------------------------------------------------
        # Metriken berechnen
        # -----------------------------------------------------

        acp = result.compute_average_cluster_purity()
        aap = result.compute_average_author_purity()

        # -----------------------------------------------------
        # Ergebnisse speichern
        # -----------------------------------------------------

        acp_list.append(acp)
        aap_list.append(aap)

        block_results[block_id] = {
            "ACP": acp,
            "AAP": aap,
            "Number of Papers": len(papers),
            "Number of True Clusters": len(t_clusters),
            "Number of Predicted Clusters": len(e_clusters),
            "Missing Papers": len(missing_in_prediction),
            "Additional Papers": len(additional_in_prediction)
        }

    # ---------------------------------------------------------
    # 4. Durchschnitt über alle Blöcke
    # ---------------------------------------------------------

    if acp_list:
        average_acp = sum(acp_list) / len(acp_list)
    else:
        average_acp = None

    if aap_list:
        average_aap = sum(aap_list) / len(aap_list)
    else:
        average_aap = None

    # ---------------------------------------------------------
    # 5. Gesamtergebnis
    # ---------------------------------------------------------

    results = {
        "Average ACP": average_acp,
        "Average AAP": average_aap,
        "Number of Blocks": len(block_results),
        "ACP per Block": acp_list,
        "AAP per Block": aap_list,
        "Blocks": block_results
    }

    return results


# =============================================================
# Verwendung
# =============================================================

if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    data_path = PROJECT_ROOT / "data" / "PredictedClusters"

    jsonfile = data_path/ "predCluster_2607_1.json"

    results = evaluate_clusters(jsonfile)

    print("\n========================================")
    print("Cluster Evaluation")
    print("========================================")

    print(
        f"Durchschnittliche ACP: "
        f"{results['Average ACP']}"
    )

    print(
        f"Durchschnittliche AAP: "
        f"{results['Average AAP']}"
    )

    print(
        f"Anzahl ausgewerteter Blöcke: "
        f"{results['Number of Blocks']}"
    )

    print("\nErgebnisse pro Block:")

    for block_id, block_result in results["Blocks"].items():

        print(f"\nBlock: {block_id}")
        print(f"  ACP: {block_result['ACP']}")
        print(f"  AAP: {block_result['AAP']}")
        print(
            f"  Papers: "
            f"{block_result['Number of Papers']}"
        )
        print(
            f"  True Clusters: "
            f"{block_result['Number of True Clusters']}"
        )
        print(
            f"  Predicted Clusters: "
            f"{block_result['Number of Predicted Clusters']}"
        )



