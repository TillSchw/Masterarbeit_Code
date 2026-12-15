import json
from pathlib import Path
from statistics import mean

import pyandre


def calculate_cluster_quality(jsonfile, pool=False):
    """
    Berechnet ACP und AAP für eine JSON-Datei mit vorhergesagten
    und tatsächlichen Clustern.

    Parameter
    ----------
    jsonfile : str
        Name der JSON-Datei.

    pool : bool, default=False
        False:
            ACP/AAP werden für jeden Block separat berechnet und
            anschließend über alle Blöcke gemittelt.

        True:
            Alle predicted und true Cluster aus allen Blöcken werden
            zu einem großen Pool zusammengeführt. ACP/AAP werden dann
            einmal auf diesem Pool berechnet.

    Returns
    -------
    dict
        Enthält ACP, AAP und zusätzliche Informationen.
    """

    # ---------------------------------------------------------
    # JSON-Datei laden
    # ---------------------------------------------------------

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    data_path = PROJECT_ROOT / "data" / "PredictedClusters" / jsonfile

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # ---------------------------------------------------------
    # Hilfsfunktion:
    # Dict mit Clustern -> Liste von pyandre.Cluster
    # ---------------------------------------------------------

    def create_pyandre_clusters(clusters, arid_dict):
        pyandre_clusters = []

        for cluster_id, papers in clusters.items():

            # Paper-IDs in ARIDs umwandeln
            arids = []

            for paper in papers:
                if paper not in arid_dict:
                    arid_dict[paper] = pyandre.Arid(paper)

                arids.append(arid_dict[paper])

            # Leere Cluster überspringen
            if arids:
                pyandre_clusters.append(
                    pyandre.Cluster(arids)
                )

        return pyandre_clusters

    # ---------------------------------------------------------
    # ARID-Cache
    #
    # Dadurch wird pyandre.Arid() für eine Paper-ID nur einmal
    # erzeugt, auch wenn das Paper mehrfach vorkommt.
    # ---------------------------------------------------------

    arid_dict = {}

    # =========================================================
    # MODUS 1:
    # Jeder Block wird separat ausgewertet
    # =========================================================

    if not pool:

        acp_values = []
        aap_values = []

        block_results = {}

        for block_id, block_data in data.items():

            pred_clusters = block_data.get("Predicted Clusters", {})
            true_clusters = block_data.get("True Clusters", {})

            # Pyandre Cluster erzeugen
            t_clusters = create_pyandre_clusters(
                true_clusters,
                arid_dict
            )

            e_clusters = create_pyandre_clusters(
                pred_clusters,
                arid_dict
            )

            # Falls ein Block keine Cluster enthält
            if not t_clusters or not e_clusters:
                block_results[block_id] = {
                    "ACP": None,
                    "AAP": None,
                    "num_true_clusters": len(t_clusters),
                    "num_predicted_clusters": len(e_clusters),
                }


                """
                print(f"Block {block_id} wird übersprungen!")

                print(f"  True Cluster:      {len(t_clusters)}")
                print(f"  Predicted Cluster: {len(e_clusters)}")

                print(f"  Original True Clusters: {true_clusters}")
                print(f"  Original Predicted Clusters: {pred_clusters}")
                """ # Der nicht ausgewertete Block sind die gesamt Metriken


                continue

            # Pyandre Result
            result = pyandre.Result(
                t_clusters,
                e_clusters
            )

            # Metriken
            acp = result.compute_average_cluster_purity()
            aap = result.compute_average_author_purity()

            acp_values.append(acp)
            aap_values.append(aap)

            block_results[block_id] = {
                "ACP": acp,
                "AAP": aap,
                "num_true_clusters": len(t_clusters),
                "num_predicted_clusters": len(e_clusters),
            }

        # Mittelwert über alle Blöcke
        overall_acp = mean(acp_values) if acp_values else None
        overall_aap = mean(aap_values) if aap_values else None

        return {
            "ACP": overall_acp,
            "AAP": overall_aap,
            "block_results": block_results,
            "num_blocks": len(data),
            "num_evaluated_blocks": len(acp_values),
            "pool": False,
        }

    # =========================================================
    # MODUS 2:
    # Alle Cluster über alle Blöcke poolen
    # =========================================================

    else:

        all_true_clusters = []
        all_pred_clusters = []

        for block_id, block_data in data.items():

            pred_clusters = block_data.get("Predicted Clusters", {})
            true_clusters = block_data.get("True Clusters", {})

            # True Cluster dieses Blocks
            true_pyandre_clusters = create_pyandre_clusters(
                true_clusters,
                arid_dict
            )

            # Predicted Cluster dieses Blocks
            pred_pyandre_clusters = create_pyandre_clusters(
                pred_clusters,
                arid_dict
            )

            # In den globalen Pool aufnehmen
            all_true_clusters.extend(true_pyandre_clusters)
            all_pred_clusters.extend(pred_pyandre_clusters)

        # -----------------------------------------------------
        # Ein einziges Pyandre Result für ALLE Blöcke
        # -----------------------------------------------------

        if not all_true_clusters or not all_pred_clusters:
            return {
                "ACP": None,
                "AAP": None,
                "pool": True,
                "num_blocks": len(data),
                "num_true_clusters": len(all_true_clusters),
                "num_predicted_clusters": len(all_pred_clusters),
            }

        result = pyandre.Result(
            all_true_clusters,
            all_pred_clusters
        )

        acp = result.compute_average_cluster_purity()
        aap = result.compute_average_author_purity()

        return {
            "ACP": acp,
            "AAP": aap,
            "pool": True,
            "num_blocks": len(data),
            "num_true_clusters": len(all_true_clusters),
            "num_predicted_clusters": len(all_pred_clusters),
        }


# =============================================================
# Beispielaufruf
# =============================================================

if __name__ == "__main__":

    jsonfile = "predCluster_2607_1.json"

    # ---------------------------------------------------------
    # Variante 1:
    # ACP/AAP für jeden Block und anschließend Mittelwert
    # ---------------------------------------------------------

    result_blocks = calculate_cluster_quality(
        jsonfile,
        pool=False
    )

    print("========================================")
    print("Auswertung pro Block")
    print("========================================")

    print(f"ACP: {result_blocks['ACP']:.4f}")
    print(f"AAP: {result_blocks['AAP']:.4f}")

    print(
        f"Ausgewertete Blöcke: "
        f"{result_blocks['num_evaluated_blocks']}/"
        f"{result_blocks['num_blocks']}"
    )

    # Einzelne Block-Ergebnisse
    for block_id, block_result in result_blocks["block_results"].items():

        print(
            f"{block_id}: "
            f"ACP={block_result['ACP']}, "
            f"AAP={block_result['AAP']}"
        )

    # ---------------------------------------------------------
    # Variante 2:
    # Alle Blöcke zusammen als großer Pool
    # ---------------------------------------------------------

    result_pool = calculate_cluster_quality(
        jsonfile,
        pool=True
    )

    print()
    print("========================================")
    print("Pool-Auswertung")
    print("========================================")

    print(f"ACP: {result_pool['ACP']:.4f}")
    print(f"AAP: {result_pool['AAP']:.4f}")

    print(
        f"True Cluster: "
        f"{result_pool['num_true_clusters']}"
    )

    print(
        f"Predicted Cluster: "
        f"{result_pool['num_predicted_clusters']}"
    )
