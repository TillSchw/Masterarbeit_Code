import pandas as pd
import numpy as np
import pickle

df = pd.read_csv("predictions/pred5.csv")


distance_matrices = {}


for block_id, block_df in df.groupby("Block"):


    papers = sorted( set(block_df["paperID_1"]).union(block_df["paperID_2"])  )
    n = len(papers)

    paper_to_idx = {
        paper: idx
        for idx, paper in enumerate(papers)
    }

    dist_matrix = np.ones((n, n))
    np.fill_diagonal(dist_matrix, 0)

    for _, row in block_df.iterrows():

        p1 = row["paperID_1"]
        p2 = row["paperID_2"]

        i = paper_to_idx[p1]
        j = paper_to_idx[p2]

        distance = 1.0 - row["prediction"]

        dist_matrix[i, j] = distance
        dist_matrix[j, i] = distance

    papers_string = [str(p) for p in papers]

    distance_matrices[block_id] = {
        "papers": papers_string,
        "matrix": dist_matrix
    }


example_block = list(distance_matrices.keys())[0]
print(distance_matrices[example_block]["papers"])
print(distance_matrices[example_block]["matrix"])


with open("distMatrizen/distance_matrices.pkl", "wb") as f:
    pickle.dump(distance_matrices, f)