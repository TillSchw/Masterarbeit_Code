from pathlib import Path
import pickle

import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

distance_matrices_path = (
    PROJECT_ROOT
    / "data"
    / "DistanzMatrizen"
    / "distance_matrices_3.pkl"
)

# Distanzmatrizen laden
with open(distance_matrices_path, "rb") as f:
    data = pickle.load(f)


# Distanz-Schwellenwert
DISTANCE_THRESHOLD = 0.5  # Beispielwert anpassen!

# Ausgabeordner
#output_path = PROJECT_ROOT / "results" / "dendrograms"
#output_path.mkdir(parents=True, exist_ok=True)


for block in data.keys():

    block = "d wood"

    papers = data[block]["papers"]
    distMatrix = np.array(data[block]["matrix"])

    # Distanzmatrix in kondensierte Form umwandeln
    condensed = squareform(distMatrix)

    # Hierarchisches Clustering (Average-Linkage)
    Z = linkage(condensed, method="average")

    # Finale Cluster bestimmen
    clusters = fcluster(
        Z,
        t=DISTANCE_THRESHOLD,
        criterion="distance"
    )

    # Anzahl der Cluster
    n_clusters = len(np.unique(clusters))

    # Dendrogramm erstellen
    plt.figure(figsize=(14, 7))

    dendrogram(
        Z,
        labels=[str(p) for p in papers],
        color_threshold=DISTANCE_THRESHOLD,
        above_threshold_color="grey",
        leaf_rotation=90,
        leaf_font_size=7
    )

    # Horizontale Schnittlinie
    plt.axhline(
        y=DISTANCE_THRESHOLD,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Distanz-Schwellenwert = {DISTANCE_THRESHOLD}"
    )

    plt.title(
        f"Dendrogramm – Block {block}\n"
        f"Average-Linkage | {n_clusters} Cluster"
    )

    plt.xlabel("Authorship Records")
    plt.ylabel("Distanz")

    plt.legend()
    plt.tight_layout()

    # Abbildung speichern
    plt.savefig(
         f"dendrograms/dendrogram_block_{block}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
          f"dendrograms/dendrogram_block_{block}.pdf",
        format="pdf",
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Block {block}: {n_clusters} Cluster "
        f"bei Schwellenwert {DISTANCE_THRESHOLD}"
    )

    # Clusterzuordnung speichern
    data[block]["cluster_assignments"] = clusters

    break
