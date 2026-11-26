import pickle
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from pathlib import Path
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / "DBLP_NN_distMatrices.pkl"

with open(distMatrices_file, "rb") as f:
    data_distMatrices = pickle.load(f)

results = []

for block in tqdm(data_distMatrices.keys(), desc="Processing blocks 1"):

    distMatrix = np.array(data_distMatrices[block]["matrix"])


    if distMatrix.size>65:
        print(distMatrix)
        break

    # Obere Dreiecksmatrix ohne Diagonale
    distances = squareform(distMatrix, checks=True)

    results.append({
        "block": block,
        "n_samples": distMatrix.shape[0],
        "min": np.min(distances),
        "max": np.max(distances),
        "mean": np.mean(distances),
        "median": np.median(distances),
        "std": np.std(distances),
        "q25": np.quantile(distances, 0.25),
        "q75": np.quantile(distances, 0.75),
        "q90": np.quantile(distances, 0.90),
        "q95": np.quantile(distances, 0.95)
    })

df_distances = pd.DataFrame(results)

#print(df_distances.to_string(index=False))

"""
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))

count = 0

for block in tqdm(data_distMatrices.keys(), desc="Processing blocks 2"):

    count+=1
    if count >200:
        break


    distMatrix = np.array(data_distMatrices[block]["matrix"])
    distances = squareform(distMatrix, checks=True)

    plt.hist(
        distances,
        bins=40,
        alpha=0.3,
        density=True,
        label=str(block)
    )

plt.xlabel("Distanz")
plt.ylabel("Dichte")
plt.title("Verteilung der Distanzen über alle Blöcke")
plt.legend()
plt.show()

"""