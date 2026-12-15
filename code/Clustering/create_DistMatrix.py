import pandas as pd
import numpy as np
import pickle

from pathlib import Path


from tqdm.auto import tqdm



def createDistMatrix(input_file,output_file):
    #Code mithilfe von ChatGPT erzeugt
    df = pd.read_csv(input_file)

    df["author_record_1"] = df["paperID_1"].astype(str) + "#" + df["position_1"].astype(str)
    df["author_record_2"] = df["paperID_2"].astype(str) + "#" + df["position_2"].astype(str)

    distance_matrices = {}


    #for block_id, block_df in df.groupby("Block"):
    for block_id, block_df in tqdm(df.groupby("Block"), total=df["Block"].nunique(), desc="Verarbeite Blöcke"):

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
            "records": papers_string, #Technisch gesehen nicht mehr Paper sondern Authorship Records d.h. Paper+Position (durch # getrennt)
            "matrix": dist_matrix
        }


    example_block = list(distance_matrices.keys())[0]
    #print(distance_matrices[example_block]["records"])
    #print(distance_matrices[example_block]["matrix"])






    with open(output_file, "wb") as f:
        pickle.dump(distance_matrices, f)


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    output_filename = "dblp_test_full_dblp_train.pkl"
    output_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / output_filename

    prediction_file_name = "DBLP_test_full_DBLP_train.csv"
    input_file = PROJECT_ROOT / "data" / "PredictedSimilarities" / prediction_file_name

    createDistMatrix(input_file, output_file)