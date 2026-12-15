


#Erste Datei hat irgendeinen komischen Fehler bei der Zuordnung der Klassen
#Einfacher es neu zu machen
from code.ML.CSVDataSet import CSVDataset
from torch.utils.data import DataLoader

import torch
import pandas as pd

from code.Clustering.create_DistMatrix import createDistMatrix
from pprint import pprint
from code.ML.ML_evaluation import *
from pathlib import Path
from code.ML.conventional_ML_training import saveReport

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def createPredictions_NN(input_file, model_path, name , createDistanceMatrizen=True, saveReportBool = True):
    

    dataset = CSVDataset(input_file)
    print("Daten geladen")
    dataloader = DataLoader(dataset, batch_size=32)

    # Import Model

    model = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )
    model.eval()

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    model.to(device)

    all_probs = []
    all_targets = []
    all_indices = []

    with torch.no_grad():
        for X, y, idx in dataloader:
            X = X.to(device)
            y = y.to(device).float()

            logits = model(X).squeeze(-1)
            probs = torch.sigmoid(logits)

            preds = (probs > 0.5).float()

            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_indices.extend(idx.cpu().numpy())



    #print(all_probs)
    #print(all_targets)
    metrics = calculateMetrics(all_targets, all_probs )
    pprint(metrics)

    report_file = PROJECT_ROOT / "reports+configs" / "reports" / (name + "_report.json")
    pprint(metrics)
    if saveReportBool:
        saveReport(metrics, report_file, test_file=input_file, model=model_path)

    # Vorhersagen als DataFrame
    results = pd.DataFrame({
        "idx": all_indices,
        "prediction": all_probs,
        "prediction_class": [int(p > 0.5) for p in all_probs],
        "target": all_targets
    })

    # Metadaten hinzufügen
    metadata = dataset.metadata.iloc[all_indices].reset_index(drop=True)

    results = pd.concat(
        [metadata, results.drop(columns=["idx"]).reset_index(drop=True)],
        axis=1
    )

    pred_file = PROJECT_ROOT / "data" / "PredictedSimilarities" / (name + "_pred.csv")


    # CSV exportieren
    results.to_csv(pred_file, index=False)
    if createDistanceMatrizen:
        print("Erstelle Distanz Matrizen")

        distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / (name + "_distMatrices.pkl")
        createDistMatrix(pred_file, distMatrices_file)

    return metrics


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    basis_name = "DBLP_FULL_NN"
    #inputfile = "kisti_full_VALIDATION.csv"
    input_path =   PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TEST_Full_scaled_embeddings.csv"
    #PROJECT_ROOT /"data"/"TrainingData"/ "QIAN_TEST_scaled.csv"

    #model_name = "NeuralNet_30_04_26-00_09.pth"
    model_path = PROJECT_ROOT / "models" / "config_DBLP_s_mediumNN_23_11_26-01_23"/ "config_DBLP_s_mediumNN_final.pth"
        #PROJECT_ROOT/ "models" / "config_QIAN_mediumNN_23_11_26-03_27"/ "config_QIAN_mediumNN_final.pth"



    #output_path = PROJECT_ROOT/"data"/"PredictedSimilarities"/(basis_name + "_pred.csv")

    #distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / (basis_name + "_distMatrices.pkl")

    createPredictions_NN(input_path, model_path, basis_name)