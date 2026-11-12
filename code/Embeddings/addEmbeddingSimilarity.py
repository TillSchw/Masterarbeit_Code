
import pickle
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import sys



#Ziel des Programmes ist es eine csv-Datei mit den Metriken zu nehmen und eine neue Spalte zu ergänzen, die ähnlichkeit der Embeddings enthält

#Laden der Embeddings



def addSimilarityOfEmbeddings(csv_path,embeddings_path, csv_output_file):
    with open(embeddings_path, "rb") as f:
        embeddings = pickle.load(f)

    #print(embeddings.keys())


    #Laden der CSV Datei

    df = pd.read_csv(csv_path)


    #Compute Similarities

    similarities = []

    #for pid1, pid2 in zip(df["paperID_1"], df["paperID_2"]):
    for pid1, pid2 in tqdm(
            zip(df["paperID_1"], df["paperID_2"]),
            total=len(df),
            desc="Berechne SPECTER Similarities"
    ):
        emb1 = embeddings.get(str(pid1))
        emb2 = embeddings.get(str(pid2))

        if emb1 is None or emb2 is None:
            similarities.append(np.nan)
        else:
            similarities.append(
                cosine_similarity(
                    np.asarray(emb1).reshape(1, -1),
                    np.asarray(emb2).reshape(1, -1)
                )[0, 0]
            )

    df["specter_similarity"] = similarities



    df.to_csv(csv_output_file, index=False)


#Alternativer Code df.apply soll bei größeren CSV Dateien langsam sein
"""def compute_similarity(row):
    paper1 = row["PaperID1"]
    paper2 = row["PaperID2"]

    emb1 = embeddings.get(paper1)
    emb2 = embeddings.get(paper2)

    # Handle missing embeddings
    if emb1 is None or emb2 is None:
        return np.nan

    sim = cosine_similarity(
        np.array(emb1).reshape(1, -1),
        np.array(emb2).reshape(1, -1)
    )[0, 0]

    return sim

# Add new column
df["specter_similarity"] = df.apply(compute_similarity, axis=1)"""

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    csv_path_input = PROJECT_ROOT / "data" / "TrainingData" / "kisti_small_TRAIN.csv"
    csv_path_output = PROJECT_ROOT / "data" / "TrainingData" / "kisti_small_TRAIN_SPECTRE.csv"
    embeddings_path = PROJECT_ROOT /"data"/"Embeddings"/"embeddings_1.pkl"



    if len(sys.argv) >= 4:
        csv_path_input = PROJECT_ROOT /"data"/"TrainingData"/ sys.argv[1]
        embeddings_path = PROJECT_ROOT / "data" / "Embeddings" / sys.argv[2]
        csv_path_output = PROJECT_ROOT / "data" / "TrainingData" / sys.argv[3]

    addSimilarityOfEmbeddings(csv_path_input, embeddings_path, csv_path_output)




