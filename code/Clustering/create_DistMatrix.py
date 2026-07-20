import pandas as pd
import numpy as np
import pickle

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

prediction_file_name = "pred6_2007.csv"
input_path = PROJECT_ROOT / "data"/"PredictedSimilarities"/ prediction_file_name

df = pd.read_csv(input_path)

df["author_record_1"] = df["paperID_1"].astype(str) + "#" + df["position_1"].astype(str)
df["author_record_2"] = df["paperID_2"].astype(str) + "#" + df["position_2"].astype(str)

distance_matrices = {}


for block_id, block_df in df.groupby("Block"):


    #papers = sorted( set(block_df["paperID_1"]).union(block_df["paperID_2"])  )
    papers = sorted(set(block_df["author_record_1"]).union(block_df["author_record_2"]))

    """papers = sorted(
        set(block_df["paperID_1"].astype(str) + "#" + block_df["position_1"].astype(str))
        .union(
            block_df["paperID_2"].astype(str) + "#" + block_df["position_2"].astype(str)
        )
    )"""


    n = len(papers)

    paper_to_idx = {
        paper: idx
        for idx, paper in enumerate(papers)
    }

    dist_matrix = np.ones((n, n))
    np.fill_diagonal(dist_matrix, 0)

    for _, row in block_df.iterrows():

        #p1 = row["paperID_1"]
        #p2 = row["paperID_2"]
        p1 = row["author_record_1"]
        p2 = row["author_record_2"]


        i = paper_to_idx[p1]
        j = paper_to_idx[p2]

        distance = 1.0 - row["prediction"]

        dist_matrix[i, j] = distance
        dist_matrix[j, i] = distance

    papers_string = [str(p) for p in papers]

    distance_matrices[block_id] = {
        "papers": papers_string, #Technisch gesehen nicht mehr Paper sondern Authorship Records d.h. Paper+Position (durch # getrennt)
        "matrix": dist_matrix
    }


example_block = list(distance_matrices.keys())[0]
print(distance_matrices[example_block]["papers"])
print(distance_matrices[example_block]["matrix"])




output_filename = "distance_matrices_3.pkl"
output_path = PROJECT_ROOT / "data"/"DistanzMatrizen"/ output_filename

with open(output_path, "wb") as f:
    pickle.dump(distance_matrices, f)