
from CSVDataSet import CSVDataset
from torch.utils.data import DataLoader
from MyNeuralNetwork import Model
import torch
import pandas as pd
from code.Clustering.create_DistMatrix import createDistMatrix
from conventional_ML_training import saveReport
from ML_evaluation import *
from pprint import pprint

from pathlib import Path



def createPredictions(csv_inputfile,model_path,name):
    #Import Data # Wichtig um zu wissen welche Dimension NN haben muss
    #Aufpassen dass Features mit denen das NN trainiert wurde mit denen übereinstimmen für die Vorhersagen generiert werden sollen

    dataset = CSVDataset(csv_inputfile)
    dataloader = DataLoader(dataset, batch_size=32)

    input_dim = dataset.getNumberFeatures()
    print(input_dim)

    #Import Model

    model = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )


    #Wenn ich einen Checkpoint laden wollen würde
    """
    model = Model(input_dim)

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])"""

    model.eval()

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    model.to(device)

    results = []
    all_preds = []
    all_indices = []


    #Inference
    with torch.no_grad():
        for X, y, idx in dataloader:
            X = X.to(device)

            outputs = model(X)


            preds = torch.sigmoid(outputs)  #
            preds = preds.detach().cpu().numpy().squeeze()

            all_preds.extend(preds)
            all_indices.extend(idx.numpy())

    # Recover metadata using indices
    meta_df = dataset.metadata.iloc[all_indices].reset_index(drop=True)

    # Add predictions
    meta_df["prediction"] = all_preds
    meta_df["prediction"] = meta_df["prediction"].astype(float).round(4)



    meta_df["prediction_class"] = (meta_df["prediction"] > 0.5).astype(int)
    meta_df["is_correct"] = meta_df["label"] == meta_df["prediction_class"]

    #Und Label
    meta_df["label"] = dataset.y[all_indices].numpy()



    # Create Report
    #meta_df["prediction"]
    #meta_df["label"]
    metrics = calculateMetrics(meta_df, ["label"], meta_df["prediction"])



    report_file = PROJECT_ROOT / "reports+configs" / "reports" / (name+"_report.json")
    pprint(metrics)
    saveReport(metrics, report_file, test_file=csv_inputfile,model=model_path)


    counts = meta_df["is_correct"].value_counts(normalize=True)

    true_ratio = counts.get(True, 0)
    false_ratio = counts.get(False, 0)

    print(f"True:  {true_ratio:.4f}")
    print(f"False: {false_ratio:.4f}")



    cols = ["cluster_1", "position_1",  "cluster_2","position_2",  "label"]

    meta_df[cols] = (
        meta_df[cols]
        .round()   # optional but helpful if values are like 1.0, 2.0
        .astype("Int64")  # pandas nullable integer type
    )

    pred_file = PROJECT_ROOT / "data" / "PredictedSimilarities" / (name + "_pred.csv")

    meta_df.to_csv(pred_file, index=False, float_format="%.4f")

    print(f"Saved predictions to {pred_file}")

    print("Erstelle Distanz Matrizen")

    distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / (name + "_distMatrices.pkl")
    createDistMatrix(pred_file, distMatrices_file)




if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    basis_name = "KISTI_NN"
    #inputfile = "kisti_full_VALIDATION.csv"
    input_path = PROJECT_ROOT /"data"/"TrainingData"/ "KISTI_TEST_scaled.csv"

    #model_name = "NeuralNet_30_04_26-00_09.pth"
    model_path =  PROJECT_ROOT/ "models" / "config_KISTI_mediumNN_22_11_26-23_27"/ "config_KISTI_mediumNN_final.pth"



    output_path = PROJECT_ROOT/"data"/"PredictedSimilarities"/(basis_name + "_pred.csv")

    distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / (basis_name + "_distMatrices.pkl")

    createPredictions(input_path, model_path, basis_name)






