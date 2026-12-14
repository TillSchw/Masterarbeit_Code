from constants import METADATA_COLUMNS
from code.ML.ML_evaluation import calculateMetrics


from pathlib import Path

import sys
import pickle

from pprint import pprint

import json

import pandas as pd

from sklearn.ensemble import RandomForestClassifier




def trainModell(train_file, model_file,
                model = RandomForestClassifier(
                        n_estimators=100,
                        max_depth=20,
                        min_samples_leaf=5,
                        max_leaf_nodes=500,
                        random_state=42,
                        n_jobs=-1
                    )
    ):
    test_file = ""


    #Training
    df = pd.read_csv(train_file)

    X_train = df.drop(METADATA_COLUMNS, axis=1)
    y_train = df["label"]                # target label

    print(X_train.columns.tolist())


    print("Trainingsdatei: ", train_file)
    print("Modell: ",model)
    print("Train size:", X_train.shape)


    # 5. Train model
    model.fit(X_train, y_train)

    #Modell abspeichern name_model = name +"_"+ timestamp +".pkl"

    with open(model_file, "wb") as f:
        pickle.dump(model, f)

    return model
    #print("-"*40)


def evaluateModell(model, test_file):

    df = pd.read_csv(test_file)

    X_test = df.drop(METADATA_COLUMNS, axis=1)
    y_test = df["label"]


    #y_pred = model.predict(X_test)

    # Predicted probabilities
    y_pred_prob = model.predict_proba(X_test)

    # Probability for class 1 (positive class)
    #y_pred_prob_class1 = y_pred_prob[:, 1]

    return calculateMetrics(y_test,y_pred_prob)



def saveReport(metrics,output_file, train_file = None, test_file = None,model=None):

    if train_file:
        metrics["Trainingsdaten"] = str(train_file)
    if train_file:
        metrics["Testdaten"] = str(test_file)

    if model:
        metrics["Model"]=str(model)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)



if __name__ == "__main__":


    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    names = ["Arnetminer","KISTI","PubMed","QIAN","zbMATH"]

    """for name in names:
        model_file = PROJECT_ROOT / "models" /"RF_Modells" /("RF_"+ name +".pkl")
        train_file = PROJECT_ROOT / "data" / "TrainingData" / (name+"_TRAIN.csv")
        trainModell(train_file, model_file)"""
    """
    model_file = PROJECT_ROOT / "models" / "RF_zbMATH.pkl"
    train_file = PROJECT_ROOT /"data" / "TrainingData" / "zbMATH_TRAIN.csv"
    test_file = PROJECT_ROOT /"data" /"TrainingData" / "zbMATH_VAL.csv"
    report_file = PROJECT_ROOT /"reports+configs" / "reports" / "RF_zbMATH_VAL.json"

    model = trainModell(train_file,model_file)
    metrics = evaluateModell(model,test_file)
    pprint(metrics)
    saveReport(metrics, report_file, train_file=train_file, test_file=test_file,model=model)
    """

    train_file = PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TRAIN_SMALL_embeddings.csv"
    name = "DBLP"
    model_file = PROJECT_ROOT / "models" / "RF_Modells" / ("RF_" + name + ".pkl")
    trainModell(train_file, model_file)