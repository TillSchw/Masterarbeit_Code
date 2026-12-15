import json
import pickle

import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from pathlib import Path

import sys
from datetime import datetime

#Wenn von der Kommandozeile aufgerufen: 1. Argument: Name der Datei in NewJSONFormatData, 2. Argument: Name der Datei der Embeddings

#Teilweise mit ChatGPT erzeugt

def createEmbeddings(data_path, embedding_path):
    MODEL_NAME = "allenai/specter2_base"
    print("device: " + ("cuda" if torch.cuda.is_available() else "cpu"))


    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()






    #data_file = "kisti_paper_SMALL.json"
    #if len(sys.argv) > 1:
    #    data_file = sys.argv[1]



    #print("datafile: " , data_file)
    #data_path = PROJECT_ROOT /"data"/"NewJSONFormatData"/data_file


    with open(data_path, "r", encoding="utf-8") as f:
        papers = json.load(f)

    print(f"Loaded {len(papers)} papers")




    # Generating embeddings
    embeddings = {}

    with torch.no_grad():

        for paper_id, paper in tqdm(papers.items()):

            title = paper.get("title", "")
            abstract = paper.get("abstract", "")

            text = f"{title} {tokenizer.sep_token} {abstract}"

            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )

            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs)

            embedding = (
                outputs.last_hidden_state[:, 0, :]
                .squeeze()
                .cpu()
                .numpy()
            )

            embeddings[paper_id] = embedding

    print(f"Created {len(embeddings)} embeddings")

    """ 
    output_file = "embeddings_2.pkl"
    if len(sys.argv) > 2:
        data_file = sys.argv[2]



    embedding_path = PROJECT_ROOT /"data"/"Embeddings"/output_file """

    with open(embedding_path, "wb") as f:
        pickle.dump(embeddings, f)


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    embedding_path = PROJECT_ROOT / "data" / "Embeddings" / "embeddings_5.pkl"
    data_path = PROJECT_ROOT / "data" / "NewJSONFormatData" / "kisti_paper_SMALL.json"


    if  len(sys.argv) >= 3:
        data_path = PROJECT_ROOT / "data" / "NewJSONFormatData" / sys.argv[1]
        embedding_path = PROJECT_ROOT / "data" / "Embeddings" / sys.argv[2]


    createEmbeddings(data_path, embedding_path)