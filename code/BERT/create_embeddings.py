import json
import pickle
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from pathlib import Path




MODEL_NAME = "allenai/specter2_base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
data_path = PROJECT_ROOT /"data"/"NewJSONFormatData"/"kisti_paper_SMALL.json"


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



embedding_path = PROJECT_ROOT /"data"/"Embeddings"/"embeddings_1.pkl"

with open(embedding_path, "wb") as f:
    pickle.dump(embeddings, f)